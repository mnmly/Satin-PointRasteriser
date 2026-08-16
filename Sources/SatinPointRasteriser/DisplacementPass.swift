import Combine
import Foundation
import Metal
import Satin

/// Drives an on-GPU displacement compute pass for the
/// ``PointRasteriserPointCloud``s of a ``PointRasteriser``. A single `encode`
/// with `cloud: nil` dispatches for **all** of the rasteriser's clouds; pass an
/// explicit `cloud:` to target one. Owns the pipeline build (with live reload),
/// auto-allocates each cloud's `displacementBuffer`, flips
/// ``PointRasteriserConfiguration/applyDisplacement`` `= true` on first encode,
/// and binds the cloud's batches + xyz + levels + displacement + colors buffers
/// each frame. The sketch only writes the kernel + any extra uniforms.
///
/// **Sketch contract** (identical to Satin-ComputeRasteriser's `DisplacementPass`).
/// The user `.metal` file is concatenated with the package's displacement
/// preamble before compile, which exposes:
///
///   * `RasterBatch` — mirrors the rasteriser's batch metadata.
///   * `scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels)` —
///     dequantises a position from the 30/20/10-bit packed buffers.
///   * `scr_decodeColorAt(pointIndex, colors)` — the point's colour as 0..1 rgba.
///   * `scr_resolveDisplacementThread(id, info, batches, batch, pointIndex,
///     localOffset)` — turns a `thread_position_in_grid` into a `(batch,
///     pointIndex)` pair, returning `false` for non-resident slots.
///   * `SCR_DISPLACEMENT_KERNEL_BUFFERS` macro (auto-bound slots 0–7) + the
///     `SCR_DISP_BUF_*` slot constants; user uniforms bind at ``bufferUser0`` (8) on.
///
/// Write a **NaN** displacement to cull a point (both the depth and color passes
/// skip a point whose displaced position is NaN — a true removal). The output
/// buffer is `device float3 *displacements` (16 B stride), indexed by
/// **pack-order** point index — the same index the rasteriser's
/// `lodSourceIndices` map to.
///
/// - Note: Architecture difference from the sibling (contract preserved): this
///   package packs a cloud's points **contiguously** (no fixed-stride slot
///   pool), so the preamble's `scr_resolveDisplacementThread` binary-searches the
///   batch table by `firstPoint` instead of dividing by a slot stride. User
///   kernels are unaffected — the helper signature and all slot constants are
///   unchanged. Displacement is applied in the raster passes (looked up through
///   the LOD buffer's `lodSourceIndices`); LOD *selection* ignores it.
public final class DisplacementPass {
    // MARK: - Buffer slot constants (mirror `SCR_DISP_BUF_*` in the preamble).
    public static let bufferBatches: Int = 0
    public static let bufferXYZLow: Int = 1
    public static let bufferXYZMed: Int = 2
    public static let bufferXYZHigh: Int = 3
    public static let bufferLevels: Int = 4
    public static let bufferDisplacements: Int = 5
    public static let bufferInfo: Int = 6
    /// Native per-point colours (packed RGBA8), so a kernel can read each point's colour.
    public static let bufferColors: Int = 7
    public static let bufferUser0: Int = 8
    public static let bufferUser1: Int = 9
    public static let bufferUser2: Int = 10
    public static let bufferUser3: Int = 11
    public static let bufferUser4: Int = 12
    public static let bufferUser5: Int = 13
    public static let bufferUser6: Int = 14
    public static let bufferUser7: Int = 15

    /// Bind extra uniforms / buffers each frame, after the pass's own bindings.
    public var bindUserBuffers: ((MTLComputeCommandEncoder) -> Void)?
    /// Fired on main after a live-reload rebuilds the pipeline.
    ///
    /// - Note: Fires whether the rebuild succeeded or not — read ``isReady`` /
    ///   ``lastError`` inside the callback to tell the two apart.
    public var onReloaded: (() -> Void)?

    // MARK: - Build state

    /// Why the most recent pipeline build failed, or `nil` if it succeeded.
    ///
    /// Cleared by any successful (re)build, so a broken live-reload edit followed
    /// by a fixed one leaves this `nil` again. Every value set here is also
    /// reported once through the rasteriser's diagnostics channel (see
    /// ``PointRasteriser/diagnostics``) tagged `"DisplacementPass"`.
    public private(set) var lastError: PassError?

    /// Whether this pass has a pipeline and the last build of it succeeded.
    ///
    /// **`isReady == false` after construction (and after the first encode) means
    /// the kernel never compiled — the pass dispatches nothing and displacement
    /// silently does nothing; check ``lastError``.** A failed *live reload* also
    /// clears this while keeping the last good pipeline: the pass keeps running
    /// the previously compiled kernel, so `isReady == false` with a non-nil
    /// pipeline means "your latest edit didn't take".
    public var isReady: Bool { pipeline != nil && lastError == nil }

    /// Errors this pass can fail with. See ``PointRasteriserPassError``.
    public typealias PassError = PointRasteriserPassError

    private weak var rasteriser: PointRasteriser?
    private let kernelURL: URL
    private let kernelName: String
    private let compiler: MetalFileCompiler
    private var pipeline: MTLComputePipelineState?
    private var cancellable: AnyCancellable?

    private struct InfoData {
        var pointsPerBatch: UInt32
        var batchCount: UInt32 = 0
        var totalPoints: UInt32 = 0
        var reserved: UInt32 = 0
    }

    public init(
        rasteriser: PointRasteriser,
        kernelURL: URL,
        kernelName: String = "computeDisplacement",
        live: Bool = true
    ) {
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

    /// Per-frame entry point. When `cloud` is `nil` this encodes a dispatch for
    /// **every** cloud on the rasteriser (each gets its own auto-allocated
    /// `displacementBuffer`); pass an explicit `cloud:` to target a single one.
    /// Call before `rasteriser.encode(...)`/`draw(...)`.
    public func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud? = nil) {
        guard let rasteriser, let pipeline else { return }
        let targets = cloud.map { [$0] } ?? rasteriser.pointClouds
        for target in targets {
            encode(for: target, rasteriser: rasteriser, pipeline: pipeline, commandBuffer: commandBuffer)
        }
    }

    /// Encode a single cloud's displacement dispatch. `InfoData` is bound
    /// per-dispatch via `setBytes` so two clouds sharing one command buffer can't
    /// race on a shared info buffer (each dispatch sees its own cloud's counts).
    private func encode(for target: PointRasteriserPointCloud, rasteriser: PointRasteriser, pipeline: MTLComputePipelineState, commandBuffer: MTLCommandBuffer) {
        guard let batchesBuffer = target.batchesBuffer,
              let xyzLow = target.xyzLowBuffer,
              let xyzMed = target.xyzMedBuffer,
              let xyzHigh = target.xyzHighBuffer,
              let levels = target.levelsBuffer,
              let colors = target.colorsBuffer,
              target.totalPoints > 0
        else { return }

        if target.displacementBuffer == nil {
            target.displacementBuffer = target.makeDisplacementBuffer(storage: .private, label: "DisplacementPass.Displacements")
        }
        guard let out = target.displacementBuffer else { return }

        if !rasteriser.configuration.applyDisplacement {
            rasteriser.configuration.applyDisplacement = true
        }

        var infoData = InfoData(pointsPerBatch: UInt32(target.pointsPerBatch), batchCount: UInt32(target.batchCount), totalPoints: UInt32(target.totalPoints))

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "DisplacementPass"
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(batchesBuffer, offset: 0, index: Self.bufferBatches)
        encoder.setBuffer(xyzLow, offset: 0, index: Self.bufferXYZLow)
        encoder.setBuffer(xyzMed, offset: 0, index: Self.bufferXYZMed)
        encoder.setBuffer(xyzHigh, offset: 0, index: Self.bufferXYZHigh)
        encoder.setBuffer(levels, offset: 0, index: Self.bufferLevels)
        encoder.setBuffer(out, offset: 0, index: Self.bufferDisplacements)
        encoder.setBytes(&infoData, length: MemoryLayout<InfoData>.size, index: Self.bufferInfo)
        encoder.setBuffer(colors, offset: 0, index: Self.bufferColors)
        bindUserBuffers?(encoder)

        let tew = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: target.totalPoints, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tew, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }

    /// Disable the rasteriser's displacement reads without destroying the cloud.
    ///
    /// - Note: The `applyDisplacement` flag is **global** to the rasteriser, not
    ///   per-pass or per-cloud. Calling `disable()` on any `DisplacementPass` turns
    ///   off displacement application for every cloud the rasteriser draws.
    public func disable() {
        rasteriser?.configuration.applyDisplacement = false
    }

    /// How this pass tags its diagnostics. Several instances usually share it, so
    /// each message also names the kernel file + function.
    private static let diagnosticPass = "DisplacementPass"

    /// (Re)build the pipeline from the kernel URL. Runs at construction and on
    /// every live-reload notification; `internal` so a test can drive a reload
    /// cycle without waiting on the filesystem watcher.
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
            rasteriser.reportDiagnostic(.error, pass: Self.diagnosticPass, """
            \(kernelURL.lastPathComponent) [\(kernelName)]: \(error.localizedDescription) \
            The pass dispatches nothing (or keeps its last good kernel, if a live reload \
            failed) — check DisplacementPass.isReady / .lastError.
            """)
        }
    }

    private func makePipeline(device: MTLDevice) throws(PassError) -> MTLComputePipelineState {
        let userSource: String
        do { userSource = try compiler.parse(kernelURL) } catch {
            throw .sourceUnavailable(url: kernelURL, underlying: error)
        }

        let source = ScrSketchPreamble.displacement + "\n" + userSource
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
