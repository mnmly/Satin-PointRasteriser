import Foundation
import Metal
import Satin

/// Drives an on-GPU displacement compute pass for the
/// ``PointRasteriserPointCloud``s of a ``PointRasteriser``. A single `encode`
/// with `cloud: nil` dispatches for **all** of the rasteriser's clouds; pass an
/// explicit `cloud:` to target one. Owns the pipeline build (with live reload),
/// auto-allocates each cloud's `displacementBuffer`, **claims the rasteriser's
/// displacement slot** on first encode, and binds the cloud's batches + xyz +
/// levels + displacement + colors buffers each frame. The sketch only writes the
/// kernel + any extra uniforms.
///
/// **Activation is per pass, not global.** `encode` claims the rasteriser's
/// displacement slot for *this* pass; ``disable()`` releases it **only if this
/// pass still holds it**. Two passes can therefore coexist without ordering
/// care: whichever encoded most recently drives the effect, and calling
/// `disable()` every frame on the ones that didn't encode is harmless. Read
/// ``PointRasteriser/isDisplacementActive`` for the resulting state. (Before
/// 0.2.0 this was a rasteriser-global `configuration.applyDisplacement` flag
/// that any pass could switch off, so consumers had to disable losers first.)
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
    public static let bufferBatches: Int = SketchPassBufferIndex.batches
    public static let bufferXYZLow: Int = SketchPassBufferIndex.xyzLow
    public static let bufferXYZMed: Int = SketchPassBufferIndex.xyzMed
    public static let bufferXYZHigh: Int = SketchPassBufferIndex.xyzHigh
    public static let bufferLevels: Int = SketchPassBufferIndex.levels
    public static let bufferDisplacements: Int = SketchPassBufferIndex.output
    public static let bufferInfo: Int = SketchPassBufferIndex.info
    /// Native per-point colours (packed RGBA8), so a kernel can read each point's colour.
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
    /// ``PointRasteriser/diagnostics``) tagged `"DisplacementPass"`.
    public var lastError: PassError? { core.lastError }

    /// Whether this pass has a pipeline and the last build of it succeeded.
    ///
    /// **`isReady == false` after construction (and after the first encode) means
    /// the kernel never compiled — the pass dispatches nothing and displacement
    /// silently does nothing; check ``lastError``.** A failed *live reload* also
    /// clears this while keeping the last good pipeline: the pass keeps running
    /// the previously compiled kernel, so `isReady == false` with a non-nil
    /// pipeline means "your latest edit didn't take".
    public var isReady: Bool { core.isReady }

    /// Errors this pass can fail with. See ``PointRasteriserPassError``.
    public typealias PassError = PointRasteriserPassError

    public init(
        rasteriser: PointRasteriser,
        kernelURL: URL,
        kernelName: String = "computeDisplacement",
        live: Bool = true
    ) {
        core = SketchComputePass(kind: .displacement, rasteriser: rasteriser, kernelURL: kernelURL, kernelName: kernelName, live: live)
    }

    /// Per-frame entry point. When `cloud` is `nil` this encodes a dispatch for
    /// **every** cloud on the rasteriser (each gets its own auto-allocated
    /// `displacementBuffer`); pass an explicit `cloud:` to target a single one.
    /// Call before `rasteriser.encode(...)`/`draw(...)`.
    ///
    /// Claims the rasteriser's displacement slot for this pass, displacing any
    /// other pass that held it.
    public func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud? = nil) {
        core.encode(commandBuffer: commandBuffer, cloud: cloud)
    }

    /// Stop this pass driving the rasteriser's displacement, without destroying
    /// any cloud's buffer.
    ///
    /// Releases the displacement slot **only if this pass currently holds it**,
    /// so calling it every frame on a pass that isn't encoding is free and
    /// cannot switch off another pass's displacement. The slot otherwise
    /// persists across frames until released or claimed by another pass.
    public func disable() {
        core.disable()
    }

    /// (Re)build the pipeline from the kernel URL. `internal` so a test can drive
    /// a reload cycle without waiting on the filesystem watcher.
    func rebuildPipeline() {
        core.rebuildPipeline()
    }
}
