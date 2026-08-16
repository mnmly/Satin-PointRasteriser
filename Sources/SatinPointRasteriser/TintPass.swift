import Combine
import Foundation
import Metal
import Satin

/// Drives an on-GPU color-tint compute pass for the
/// ``PointRasteriserPointCloud``s of a ``PointRasteriser``. A single `encode`
/// with `cloud: nil` dispatches for **all** of the rasteriser's clouds; pass an
/// explicit `cloud:` to target one. Mirror of ``DisplacementPass``: owns the
/// pipeline build (with live reload), auto-allocates each cloud's `tintBuffer`,
/// flips
/// ``PointRasteriserConfiguration/applyTint`` `= true` on first encode, and binds
/// the cloud's batches + xyz + levels + tint + colors buffers each frame.
///
/// **Sketch contract** (identical to Satin-ComputeRasteriser's `TintPass`). The
/// preamble exposes `RasterBatch`, `scr_decodePointAt`, `scr_decodeColorAt`,
/// `scr_resolveTintThread`, the `SCR_TINT_BUF_*` slot constants, and the
/// `SCR_TINT_KERNEL_BUFFERS` macro (auto-bound slots 0–7; user uniforms at
/// ``bufferUser0`` (8) on). The output buffer is `device float4 *tints`
/// (pack-order index). The color pass composes `final = mix(stored.rgb,
/// tint.rgb, tint.a)`, so `tint.a == 0` is a pass-through, `tint.a == 1` a full
/// replacement, and a **negative** `tint.a` a discard sentinel (the point
/// contributes nothing → a pixel covered only by such points is transparent).
///
/// - Note: Nearest-point render mode ignores tint (mirrors the sibling); tint is
///   applied only in `.highQualityAverage` mode. See ``DisplacementPass`` for the
///   contiguous-packing note about the internal thread-resolve.
public final class TintPass {
    // MARK: - Buffer slot constants (mirror `SCR_TINT_BUF_*` in the preamble).
    public static let bufferBatches: Int = 0
    public static let bufferXYZLow: Int = 1
    public static let bufferXYZMed: Int = 2
    public static let bufferXYZHigh: Int = 3
    public static let bufferLevels: Int = 4
    public static let bufferTints: Int = 5
    public static let bufferInfo: Int = 6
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
    /// ``PointRasteriser/diagnostics``) tagged `"TintPass"`.
    public private(set) var lastError: PassError?

    /// Whether this pass has a pipeline and the last build of it succeeded.
    ///
    /// **`isReady == false` after construction (and after the first encode) means
    /// the kernel never compiled — the pass dispatches nothing and the tint
    /// silently does nothing; check ``lastError``.** A failed *live reload* also
    /// clears this while keeping the last good pipeline: the pass keeps running
    /// the previously compiled kernel, so `isReady == false` with a non-nil
    /// pipeline means "your latest edit didn't take".
    public var isReady: Bool { pipeline != nil && lastError == nil }

    /// Errors this pass can fail with. See ``PointRasteriserPassError``.
    public typealias PassError = PointRasteriserPassError

    /// Opt this tint into **translucent defocus** (weighted-blended OIT). The
    /// kernel writes a circle-of-confusion into `tints[i].a`; the rasteriser then
    /// treats defocused points as translucent (skip depth write, accumulate
    /// coverage-weighted) instead of a colour mix. Flips
    /// ``PointRasteriserConfiguration/tintAlphaIsCoverage`` on encode.
    public var alphaIsCoverage: Bool = false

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
        kernelName: String = "computeTint",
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
    /// `tintBuffer`); pass an explicit `cloud:` to target a single one. Call
    /// before `rasteriser.encode(...)`.
    public func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud? = nil) {
        guard let rasteriser, let pipeline else { return }
        if rasteriser.configuration.tintAlphaIsCoverage != alphaIsCoverage {
            rasteriser.configuration.tintAlphaIsCoverage = alphaIsCoverage
        }
        let targets = cloud.map { [$0] } ?? rasteriser.pointClouds
        for target in targets {
            encode(for: target, rasteriser: rasteriser, pipeline: pipeline, commandBuffer: commandBuffer)
        }
    }

    /// Encode a single cloud's tint dispatch. `InfoData` is bound per-dispatch via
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

        if target.tintBuffer == nil {
            target.tintBuffer = target.makeTintBuffer(storage: .private, label: "TintPass.Tints")
        }
        guard let out = target.tintBuffer else { return }

        if !rasteriser.configuration.applyTint {
            rasteriser.configuration.applyTint = true
        }

        var infoData = InfoData(pointsPerBatch: UInt32(target.pointsPerBatch), batchCount: UInt32(target.batchCount), totalPoints: UInt32(target.totalPoints))

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "TintPass"
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(batchesBuffer, offset: 0, index: Self.bufferBatches)
        encoder.setBuffer(xyzLow, offset: 0, index: Self.bufferXYZLow)
        encoder.setBuffer(xyzMed, offset: 0, index: Self.bufferXYZMed)
        encoder.setBuffer(xyzHigh, offset: 0, index: Self.bufferXYZHigh)
        encoder.setBuffer(levels, offset: 0, index: Self.bufferLevels)
        encoder.setBuffer(out, offset: 0, index: Self.bufferTints)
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

    /// Disable the color pass's tint reads without destroying the cloud.
    ///
    /// - Note: The `applyTint` flag is **global** to the rasteriser, not per-pass
    ///   or per-cloud. Calling `disable()` on any `TintPass` turns off tint
    ///   application for every cloud the rasteriser draws.
    public func disable() {
        rasteriser?.configuration.applyTint = false
    }

    /// How this pass tags its diagnostics. Several instances usually share it, so
    /// each message also names the kernel file + function.
    private static let diagnosticPass = "TintPass"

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
            failed) — check TintPass.isReady / .lastError.
            """)
        }
    }

    private func makePipeline(device: MTLDevice) throws(PassError) -> MTLComputePipelineState {
        let userSource: String
        do { userSource = try compiler.parse(kernelURL) } catch {
            throw .sourceUnavailable(url: kernelURL, underlying: error)
        }

        let source = ScrSketchPreamble.tint + "\n" + userSource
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
