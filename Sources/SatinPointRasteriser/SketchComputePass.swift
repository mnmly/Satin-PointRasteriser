import Combine
import Foundation
import Metal
import Satin

/// Which of the two per-point sketch effects a ``SketchComputePass`` drives.
/// Everything that differs between ``DisplacementPass`` and ``TintPass`` lives
/// here; the pass body itself is shared.
enum SketchPassKind {
    case displacement
    case tint

    /// Diagnostics tag + compute-encoder label. Several instances usually share
    /// it, so each message also names the kernel file + function.
    var label: String {
        switch self {
        case .displacement: return "DisplacementPass"
        case .tint: return "TintPass"
        }
    }

    /// The `kernelName:` used when the caller doesn't supply one.
    var defaultKernelName: String {
        switch self {
        case .displacement: return "computeDisplacement"
        case .tint: return "computeTint"
        }
    }

    /// The MSL prepended to the user's kernel source. Sketch ABI — see
    /// ``ScrSketchPreamble``.
    var preamble: String {
        switch self {
        case .displacement: return ScrSketchPreamble.displacement
        case .tint: return ScrSketchPreamble.tint
        }
    }

    /// Buffer slot the kernel's output is bound at (`SCR_*_BUF_OUT`).
    var outputBufferIndex: Int { 5 }

    /// The cloud property this pass writes, auto-allocated on first encode.
    var outputBuffer: ReferenceWritableKeyPath<PointRasteriserPointCloud, MTLBuffer?> {
        switch self {
        case .displacement: return \.displacementBuffer
        case .tint: return \.tintBuffer
        }
    }

    /// Allocate the cloud's output buffer (`float3` vs `float4` stride).
    func makeOutputBuffer(for cloud: PointRasteriserPointCloud) -> MTLBuffer? {
        switch self {
        case .displacement: return cloud.makeDisplacementBuffer(storage: .private, label: "DisplacementPass.Displacements")
        case .tint: return cloud.makeTintBuffer(storage: .private, label: "TintPass.Tints")
        }
    }
}

/// The engine behind ``DisplacementPass`` and ``TintPass``, which are ~90%
/// identical: same pipeline build + live reload, same per-cloud dispatch, same
/// slot bindings, same diagnostics. Only ``SketchPassKind`` differs.
///
/// Composition rather than a base class on purpose: Swift forbids a `public`
/// class from inheriting an `internal` one, so a shared superclass would have to
/// be public, and neither concrete pass is subclassable by consumers. A shared
/// core keeps the public surface at exactly the two documented types.
final class SketchComputePass {
    let kind: SketchPassKind

    /// Bind extra uniforms / buffers each frame, after the pass's own bindings.
    var bindUserBuffers: ((MTLComputeCommandEncoder) -> Void)?
    /// Fired on main after a live-reload rebuilds the pipeline.
    var onReloaded: (() -> Void)?
    /// Tint only: claim the slot in translucent-defocus (weighted-blended OIT)
    /// mode. Read at each `encode`, so a mid-session change takes effect on the
    /// next frame the pass encodes.
    var alphaIsCoverage: Bool = false
    /// Tint + coverage mode only: the tint alpha at/above which a point stops
    /// occluding. Read at each `encode` and carried with the slot claim.
    var occlusionThreshold: Float = 0.5

    /// Why the most recent pipeline build failed, or `nil` if it succeeded.
    private(set) var lastError: PointRasteriserPassError?

    /// Whether this pass has a pipeline and the last build of it succeeded.
    var isReady: Bool { pipeline != nil && lastError == nil }

    private weak var rasteriser: PointRasteriser?
    private let kernelURL: URL
    private let kernelName: String
    private let compiler: MetalFileCompiler
    private var pipeline: MTLComputePipelineState?
    private var cancellable: AnyCancellable?

    /// This pass's identity for the rasteriser's effect slot. The core is 1:1
    /// with its public wrapper, so its identity *is* the pass's identity.
    private var slotOwner: ObjectIdentifier { ObjectIdentifier(self) }

    /// Mirrors `Scr{Displacement,Tint}Info` in the preamble.
    private struct InfoData {
        var pointsPerBatch: UInt32
        var batchCount: UInt32 = 0
        var totalPoints: UInt32 = 0
        var reserved: UInt32 = 0
    }

    init(kind: SketchPassKind, rasteriser: PointRasteriser, kernelURL: URL, kernelName: String, live: Bool) {
        self.kind = kind
        self.rasteriser = rasteriser
        self.kernelURL = kernelURL
        self.kernelName = kernelName
        self.compiler = MetalFileCompiler(watch: live)
        rebuildPipeline()
        if live {
            cancellable = compiler.onUpdatePublisher
                .receive(on: DispatchQueue.main)
                .sink { [weak self] in self?.rebuildPipeline(); self?.onReloaded?() }
        }
    }

    /// Per-frame entry point. `cloud == nil` dispatches for every cloud on the
    /// rasteriser; an explicit cloud targets one.
    func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud?) {
        guard let rasteriser, let pipeline else { return }
        let targets = cloud.map { [$0] } ?? rasteriser.pointClouds
        for target in targets {
            encode(for: target, rasteriser: rasteriser, pipeline: pipeline, commandBuffer: commandBuffer)
        }
    }

    /// Encode a single cloud's dispatch. `InfoData` is bound per-dispatch via
    /// `setBytes` so two clouds sharing one command buffer can't race on a shared
    /// info buffer (each dispatch sees its own cloud's counts).
    private func encode(for target: PointRasteriserPointCloud, rasteriser: PointRasteriser, pipeline: MTLComputePipelineState, commandBuffer: MTLCommandBuffer) {
        guard let batchesBuffer = target.batchesBuffer,
              let xyzLow = target.xyzLowBuffer,
              let xyzMed = target.xyzMedBuffer,
              let xyzHigh = target.xyzHighBuffer,
              let levels = target.levelsBuffer,
              let colors = target.colorsBuffer,
              target.totalPoints > 0
        else { return }
        target.willBeRead(by: commandBuffer)

        if target[keyPath: kind.outputBuffer] == nil {
            target[keyPath: kind.outputBuffer] = kind.makeOutputBuffer(for: target)
        }
        guard let out = target[keyPath: kind.outputBuffer] else { return }

        // Claim the effect slot for *this* pass. Only a pass that actually
        // dispatched work turns its effect on.
        rasteriser.claimEffectSlot(kind, owner: slotOwner, alphaIsCoverage: alphaIsCoverage, occlusionThreshold: occlusionThreshold)

        var infoData = InfoData(pointsPerBatch: UInt32(target.pointsPerBatch), batchCount: UInt32(target.batchCount), totalPoints: UInt32(target.totalPoints))

        guard let encoder = rasteriser.passTimingRecorder.makeComputeEncoder(commandBuffer, label: kind.label) else { return }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(batchesBuffer, offset: 0, index: SketchPassBufferIndex.batches)
        encoder.setBuffer(xyzLow, offset: 0, index: SketchPassBufferIndex.xyzLow)
        encoder.setBuffer(xyzMed, offset: 0, index: SketchPassBufferIndex.xyzMed)
        encoder.setBuffer(xyzHigh, offset: 0, index: SketchPassBufferIndex.xyzHigh)
        encoder.setBuffer(levels, offset: 0, index: SketchPassBufferIndex.levels)
        encoder.setBuffer(out, offset: 0, index: kind.outputBufferIndex)
        encoder.setBytes(&infoData, length: MemoryLayout<InfoData>.size, index: SketchPassBufferIndex.info)
        encoder.setBuffer(colors, offset: 0, index: SketchPassBufferIndex.colors)
        bindUserBuffers?(encoder)

        let tew = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: target.totalPoints, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tew, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }

    /// Release this pass's effect slot — a no-op unless it currently holds it.
    func disable() {
        rasteriser?.releaseEffectSlot(kind, owner: slotOwner)
    }

    /// (Re)build the pipeline from the kernel URL. Runs at construction and on
    /// every live-reload notification.
    ///
    /// A failure **keeps the last good pipeline** — a broken edit mid-session
    /// leaves the previously compiled kernel running instead of silently dropping
    /// the effect — and records it in ``lastError`` + the rasteriser's
    /// diagnostics. A success clears ``lastError``.
    func rebuildPipeline() {
        guard let rasteriser else { return }
        do {
            pipeline = try makePipeline(device: rasteriser.context.device)
            lastError = nil
        } catch {
            lastError = error
            // The channel replaces the old print(): a WABF host never sees stdout,
            // and dedup here is per unique message, so a *different* second failure
            // (e.g. a compile error after a name typo) still comes through.
            rasteriser.reportDiagnostic(.error, pass: kind.label, """
            \(kernelURL.lastPathComponent) [\(kernelName)]: \(error.localizedDescription) \
            The pass dispatches nothing (or keeps its last good kernel, if a live reload \
            failed) — check \(kind.label).isReady / .lastError.
            """)
        }
    }

    private func makePipeline(device: MTLDevice) throws(PointRasteriserPassError) -> MTLComputePipelineState {
        let userSource: String
        do { userSource = try compiler.parse(kernelURL) } catch {
            throw .sourceUnavailable(url: kernelURL, underlying: error)
        }

        let source = kind.preamble + "\n" + userSource
        let library: MTLLibrary
        do { library = try device.makeLibrary(source: source, options: nil) } catch {
            throw .compilationFailed(underlying: error)
        }

        guard let function = library.makeFunction(name: kernelName) else {
            throw .kernelNotFound(name: kernelName, file: kernelURL.lastPathComponent)
        }

        do { return try device.makeComputePipelineState(function: function) } catch {
            throw .pipelineCreationFailed(name: kernelName, underlying: error)
        }
    }
}

/// The auto-bound slots both sketch passes share (mirroring `SCR_DISP_BUF_*` /
/// `SCR_TINT_BUF_*` in the preambles). Re-published as the two passes' public
/// `buffer*` constants, which are the ABI consumers bind against.
enum SketchPassBufferIndex {
    static let batches = 0
    static let xyzLow = 1
    static let xyzMed = 2
    static let xyzHigh = 3
    static let levels = 4
    static let output = 5
    static let info = 6
    static let colors = 7
    static let user0 = 8
    static let user1 = 9
    static let user2 = 10
    static let user3 = 11
    static let user4 = 12
    static let user5 = 13
    static let user6 = 14
    static let user7 = 15
}
