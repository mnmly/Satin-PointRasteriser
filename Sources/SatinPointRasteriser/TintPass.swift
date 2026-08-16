import Foundation
import Metal
import Satin

/// Drives an on-GPU color-tint compute pass for the
/// ``PointRasteriserPointCloud``s of a ``PointRasteriser``. A single `encode`
/// with `cloud: nil` dispatches for **all** of the rasteriser's clouds; pass an
/// explicit `cloud:` to target one. Mirror of ``DisplacementPass``: owns the
/// pipeline build (with live reload), auto-allocates each cloud's `tintBuffer`,
/// **claims the rasteriser's tint slot** on first encode, and binds the cloud's
/// batches + xyz + levels + tint + colors buffers each frame.
///
/// **Activation is per pass, not global.** `encode` claims the rasteriser's tint
/// slot for *this* pass (along with its ``alphaIsCoverage`` mode); ``disable()``
/// releases it **only if this pass still holds it**, so calling `disable()` every
/// frame on an idle pass is harmless and can never switch off another pass's
/// tint. Read ``PointRasteriser/isTintActive`` /
/// ``PointRasteriser/isTintAlphaCoverage`` for the resulting state.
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
    public static let bufferBatches: Int = SketchPassBufferIndex.batches
    public static let bufferXYZLow: Int = SketchPassBufferIndex.xyzLow
    public static let bufferXYZMed: Int = SketchPassBufferIndex.xyzMed
    public static let bufferXYZHigh: Int = SketchPassBufferIndex.xyzHigh
    public static let bufferLevels: Int = SketchPassBufferIndex.levels
    public static let bufferTints: Int = SketchPassBufferIndex.output
    public static let bufferInfo: Int = SketchPassBufferIndex.info
    public static let bufferColors: Int = SketchPassBufferIndex.colors
    public static let bufferUser0: Int = SketchPassBufferIndex.user0
    public static let bufferUser1: Int = SketchPassBufferIndex.user1
    public static let bufferUser2: Int = SketchPassBufferIndex.user2
    public static let bufferUser3: Int = SketchPassBufferIndex.user3
    public static let bufferUser4: Int = SketchPassBufferIndex.user4
    public static let bufferUser5: Int = SketchPassBufferIndex.user5
    public static let bufferUser6: Int = SketchPassBufferIndex.user6
    public static let bufferUser7: Int = SketchPassBufferIndex.user7

    /// Shared implementation; see ``SketchComputePass``.
    private let core: SketchComputePass

    /// Bind extra uniforms / buffers each frame, after the pass's own bindings.
    public var bindUserBuffers: ((MTLComputeCommandEncoder) -> Void)? {
        get { core.bindUserBuffers }
        set { core.bindUserBuffers = newValue }
    }

    /// Fired on main after a live-reload rebuilds the pipeline.
    ///
    /// - Note: Fires whether the rebuild succeeded or not — read ``isReady`` /
    ///   ``lastError`` inside the callback to tell the two apart.
    public var onReloaded: (() -> Void)? {
        get { core.onReloaded }
        set { core.onReloaded = newValue }
    }

    // MARK: - Build state

    /// Why the most recent pipeline build failed, or `nil` if it succeeded.
    ///
    /// Cleared by any successful (re)build, so a broken live-reload edit followed
    /// by a fixed one leaves this `nil` again. Every value set here is also
    /// reported once through the rasteriser's diagnostics channel (see
    /// ``PointRasteriser/diagnostics``) tagged `"TintPass"`.
    public var lastError: PassError? { core.lastError }

    /// Whether this pass has a pipeline and the last build of it succeeded.
    ///
    /// **`isReady == false` after construction (and after the first encode) means
    /// the kernel never compiled — the pass dispatches nothing and the tint
    /// silently does nothing; check ``lastError``.** A failed *live reload* also
    /// clears this while keeping the last good pipeline: the pass keeps running
    /// the previously compiled kernel, so `isReady == false` with a non-nil
    /// pipeline means "your latest edit didn't take".
    public var isReady: Bool { core.isReady }

    /// Errors this pass can fail with. See ``PointRasteriserPassError``.
    public typealias PassError = PointRasteriserPassError

    /// Opt this tint into **translucent defocus** (weighted-blended OIT). The
    /// kernel writes a circle-of-confusion into `tints[i].a`; the rasteriser then
    /// treats defocused points as translucent (skip depth write, accumulate
    /// coverage-weighted) instead of a colour mix.
    ///
    /// Read at each ``encode(commandBuffer:cloud:)`` and carried with the slot
    /// claim, so the rasteriser always uses the **active** tint pass's mode.
    public var alphaIsCoverage: Bool {
        get { core.alphaIsCoverage }
        set { core.alphaIsCoverage = newValue }
    }

    /// ``alphaIsCoverage`` only: the tint alpha at/above which a point **stops
    /// occluding**.
    ///
    /// Translucency has to stay occlusion-aware or the render is an x-ray. In
    /// coverage mode a point writes the nearest-surface depth buffer only while
    /// `tints[i].a < occlusionThreshold`; the colour pass then depth-tests its OIT
    /// accumulation against that buffer (leniently — a pixel with no settled depth,
    /// i.e. covered only by non-occluding points, still accumulates).
    ///
    /// So: in-focus and mildly defocused points occlude what is behind them, and
    /// heavily defocused ones neither occlude nor get culled in front of sharp
    /// geometry. At the extreme, every alpha `0` collapses the accumulation to the
    /// front surface — visually the same as coverage mode off. Lower the threshold
    /// to let blur bleed through more geometry, raise it toward `1` to keep even
    /// very defocused points opaque.
    ///
    /// Read at each ``encode(commandBuffer:cloud:)`` and carried with the slot
    /// claim, exactly like ``alphaIsCoverage``.
    public var occlusionThreshold: Float {
        get { core.occlusionThreshold }
        set { core.occlusionThreshold = newValue }
    }

    public init(
        rasteriser: PointRasteriser,
        kernelURL: URL,
        kernelName: String = "computeTint",
        live: Bool = true
    ) {
        core = SketchComputePass(kind: .tint, rasteriser: rasteriser, kernelURL: kernelURL, kernelName: kernelName, live: live)
    }

    /// Per-frame entry point. When `cloud` is `nil` this encodes a dispatch for
    /// **every** cloud on the rasteriser (each gets its own auto-allocated
    /// `tintBuffer`); pass an explicit `cloud:` to target a single one. Call
    /// before `rasteriser.encode(...)`.
    ///
    /// Claims the rasteriser's tint slot for this pass, displacing any other pass
    /// that held it.
    public func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud? = nil) {
        core.encode(commandBuffer: commandBuffer, cloud: cloud)
    }

    /// Stop this pass driving the rasteriser's tint, without destroying any
    /// cloud's buffer.
    ///
    /// Releases the tint slot **only if this pass currently holds it**, so
    /// calling it every frame on a pass that isn't encoding is free and cannot
    /// switch off another pass's tint. The slot otherwise persists across frames
    /// until released or claimed by another pass.
    public func disable() {
        core.disable()
    }

    /// (Re)build the pipeline from the kernel URL. `internal` so a test can drive
    /// a reload cycle without waiting on the filesystem watcher.
    func rebuildPipeline() {
        core.rebuildPipeline()
    }
}
