#if os(macOS)
import Foundation
import Observation
import SatinPointRasteriser
import simd

/// Mirror of `SwiftPDAL.ResidencyPolicy` that doesn't require importing
/// SwiftPDAL into this state type (which should stay lightweight even when
/// the streaming module is unavailable).
enum StreamingResidencyChoice: String, CaseIterable, Hashable {
    /// SwiftPDAL's `frustumFirstThenHalo` — frustum-visible chunks first,
    /// then surround the camera with leftover budget.
    case halo
    /// SwiftPDAL's `distanceOnly` — no frustum gate, fill nearest-first.
    /// Matches the "load it all" feel of non-streaming renderers.
    case distance
}

/// Observable mirror of ``PointRasteriserConfiguration`` (plus DoF + status
/// fields) driving the example app's settings UI. The renderer rebuilds a
/// fresh ``PointRasteriserConfiguration`` from this state every frame and
/// assigns it to `rasteriser.configuration` (see
/// `PointRasteriserExampleRenderer.update()`), so every slider/toggle here
/// takes effect on the next frame with no extra plumbing.
///
/// Displacement / tint activation is **not** mirrored here: it isn't
/// configuration at all any more, but a slot owned by whichever
/// ``DisplacementPass`` / ``TintPass`` most recently encoded (see
/// ``PointRasteriser/isDisplacementActive``), so a config push from this state
/// can't disturb it. LOD capacity is fixed per-cloud at
/// ``PointRasteriserPointCloud`` creation (defaulting to the full source count so
/// overflow can't happen), so it isn't a per-frame config knob.
@Observable
final class PointRasteriserExampleState {
    // MARK: - Status

    var status: String = "Fixture (64³ cube grid)"
    var errorMessage: String?
    var isLoading: Bool = false

    // MARK: - Streaming (COPC)

    /// `true` once a COPC source is loaded; drives streaming-only UI (budget
    /// slider, residency toggle, telemetry overlay). `false` in fixture/PLY mode.
    var isStreaming: Bool = false
    /// Resident chunk/point/free-slot telemetry, refreshed each frame from the
    /// active ``StreamingAdapter``(s). Zero in non-streaming mode.
    var streamingChunks: Int = 0
    var streamingPoints: Int = 0
    var streamingFreeSlots: Int = 0
    /// Guaranteed-coverage coarse chunks pinned resident (never evicted).
    var streamingPinnedChunks: Int = 0
    /// Decoded chunks queued but not yet uploaded (integration backlog).
    var streamingPendingUploads: Int = 0
    /// Ticks where a decoded chunk couldn't upload (slot pool full → never-fill risk).
    var streamingStarvedTicks: Int = 0
    /// Decode/publish throughput, millions of points per second.
    var streamingDecodeMPS: Double = 0
    /// Source decode-queue back-pressure (nodes scheduled, not yet decoding).
    var streamingDecodePending: Int = 0
    /// Source nodes currently mid-decode.
    var streamingDecodeInFlight: Int = 0
    /// Live residency detail target (screen px per node; smaller = more detail).
    var streamingTargetChunkPx: Float = 256
    /// Total streaming budget in MB, split equally across concurrently loaded
    /// COPC sources.
    var streamingBudgetMB: Int = 1024
    var streamingResidency: StreamingResidencyChoice = .halo

    // MARK: - Render mode

    var renderMode: RenderMode = .highQualityAverage
    var enableSimdAggregation: Bool = false

    // MARK: - Point sizing

    /// Which ``PointSizing`` case the UI is editing. The two cases' parameters
    /// are kept in separate fields below so flipping the picker back and forth
    /// doesn't lose the other mode's settings.
    enum PointSizingMode: String, CaseIterable, Hashable {
        case screen
        case world
    }

    var pointSizingMode: PointSizingMode = .screen
    /// `.screenSpace(pixels:)` — on-screen disc diameter.
    var pointSizePixels: Float = 5.0
    /// `.worldSpace(radius:)` — sphere radius in scene units.
    var pointSizeRadius: Float = 0.01
    /// `.worldSpace(minimumPixels:maximumPixels:)` — only meaningful in world
    /// mode, which is why the UI shows these two only there.
    var pointSizeMinimumPixels: Float = 1.0
    var pointSizeMaximumPixels: Float = 6.0

    /// The state above as the rasteriser's single point-sizing knob.
    var pointSizing: PointSizing {
        switch pointSizingMode {
        case .screen:
            return .screenSpace(pixels: pointSizePixels)
        case .world:
            return .worldSpace(radius: pointSizeRadius, minimumPixels: pointSizeMinimumPixels, maximumPixels: pointSizeMaximumPixels)
        }
    }

    /// Analytic per-point edge antialiasing (soft ~1px disc silhouette).
    var pointEdgeAntialiasing: Bool = false

    // MARK: - LOD & culling

    var enableFrustumCulling: Bool = true
    var enableCLOD: Bool = true
    var lodBias: Int = 0
    var enableLODDither: Bool = true
    /// Amortization budget in **source points/frame**; `0` = full sweep every frame.
    var lodPointsPerFrame: Int = 0

    // MARK: - LOD sweep telemetry (read-only; refreshed each frame from the front cloud)

    var lodSweepProgress: Float = 1
    var lodCount: Int = 0
    var lodOverflow: Int = 0
    var lodOverflowed: Bool = false
    /// `true` when last frame's full-sweep LODSelect was skipped (static scene).
    var lodSelectSkipped: Bool = false

    // MARK: - Rejection / hole fill / depth test

    var enablePointRejection: Bool = false
    var rejectionConeThreshold: Float = 0.5
    var holeFillIterations: Int = 0
    var depthTolerance: Float = 0.01

    // MARK: - Scene / debug

    var writesSceneDepth: Bool = true
    var backgroundColor: SIMD4<Float> = .zero
    var colorizeChunks: Bool = false
    var colorizeOverdraw: Bool = false

    // MARK: - Motion blur

    var motionBlur: Float = 0.0
    var motionBlurSamples: Int = 8
    var motionBlurMaxSpread: Float = 64.0

    // MARK: - Sine-wave displacement demo ('D' key / toggle)

    var sineDisplacementEnabled: Bool = false
    /// Wave amplitude as a **fraction of the loaded cloud's radius**, so the same
    /// slider is visible on a unit-cube fixture and a 100 m COPC scene alike. The
    /// renderer multiplies this by the cloud radius before binding it to the kernel.
    var sineDisplacementAmplitude: Float = 0.08
    /// Wave frequency in **cycles across the cloud's radius** (also scale-normalized
    /// by the renderer), so the sine stays coherent regardless of world extent.
    var sineDisplacementFrequency: Float = 7.0

    // MARK: - Depth of field (thin-lens DisplacementPass scatter + TintPass coverage)

    var dofEnabled: Bool = false
    /// Translucent defocus. Alone, that means weighted-blended OIT
    /// (``TintPass/alphaIsCoverage``); combined with ``dofLensScatter`` the tint
    /// pass is replaced by stochastic transparency inside the scatter kernel,
    /// which converges to true alpha compositing under ``dofAccumulate``.
    /// Off by default: combined with ``dofPostBokeh`` it double-counts defocus
    /// (points thin out *and* get blurred, darkening over the background).
    /// Pair it with ``dofLensScatter`` instead.
    var dofTranslucent: Bool = false
    /// Stochastic thin-lens aperture scatter (``DisplacementPass``): one aperture
    /// sample per point per frame, converging to true bokeh under accumulation.
    /// Off by default so the always-on ``dofPostBokeh`` isn't double-blurred;
    /// enable for ground-truth stills (with ``dofAccumulate``).
    var dofLensScatter: Bool = false
    /// Focus on the loaded cloud's centre rather than ``dofFocus``.
    var dofAutoFocus: Bool = true
    var dofFocus: Float = 1.0
    var dofFocusMax: Float = 10
    /// Lens f-number `N`. Aperture radius `A = (f / (2N)) * dofCocScale`.
    var dofFStop: Float = 2.0
    /// Artistic exaggeration of the aperture. A physically exact lens at these
    /// scene scales yields a ~1 px CoC, so the demo needs a multiplier.
    var dofCocScale: Float = 8.0
    /// Aperture shape: `0` = circle, `3…9` = regular N-gon (bladed iris).
    var dofBlades: Int = 0
    /// Ceiling on translucent defocus: the OIT alpha a fully blurred point gets,
    /// and — with ``dofLensScatter`` — its per-frame stochastic discard probability.
    var dofMaxDefocus: Float = 0.85
    /// ``TintPass/occlusionThreshold``: a defocused point stops occluding (stops
    /// writing depth) once its circle-of-confusion alpha reaches this. Lower =
    /// blur bleeds through more geometry; higher = even blurry points stay solid.
    /// OIT only — inert when ``dofLensScatter`` switches to stochastic transparency.
    var dofOcclusionThreshold: Float = 0.5
    /// Post-process scatter-as-gather bokeh over the resolved image: blurs each
    /// pixel by the circle of confusion reconstructed from the depth texture,
    /// with foreground/background occlusion layering. Independent of (and
    /// combinable with) ``dofLensScatter``.
    var dofPostBokeh: Bool = true
    /// Taps per pixel in the post-process gather (golden-angle spiral). Higher =
    /// less residual noise per frame; the accumulation pass averages the rest.
    var dofSampleCount: Int = 32
    /// Upper bound on the post-process CoC radius, in pixels. Doubles as the
    /// gather's search radius, so it bounds the pass's cost as well as its blur.
    var dofMaxCocPx: Float = 24
    /// Average successive frames while the image is otherwise static, so the
    /// one-sample-per-frame aperture scatter converges to ground-truth bokeh.
    var dofAccumulate: Bool = true
    /// Read-only: frames folded into the current accumulation (0 = not accumulating).
    var dofAccumulatedFrames: Int = 0

    /// Builds a fresh ``PointRasteriserConfiguration`` from the current state.
    /// `lodCapacity` is intentionally left out; see the type doc comment.
    func makeConfiguration() -> PointRasteriserConfiguration {
        PointRasteriserConfiguration(
            renderMode: renderMode,
            depthTolerance: depthTolerance,
            backgroundColor: backgroundColor,
            enableFrustumCulling: enableFrustumCulling,
            lodBias: lodBias,
            enableCLOD: enableCLOD,
            enableLODDither: enableLODDither,
            holeFillIterations: holeFillIterations,
            colorizeChunks: colorizeChunks,
            colorizeOverdraw: colorizeOverdraw,
            pointSizing: pointSizing,
            writesSceneDepth: writesSceneDepth,
            motionBlur: motionBlur,
            motionBlurSamples: motionBlurSamples,
            motionBlurMaxSpread: motionBlurMaxSpread,
            enableSimdAggregation: enableSimdAggregation,
            lodPointsPerFrame: lodPointsPerFrame,
            enablePointRejection: enablePointRejection,
            rejectionConeThreshold: rejectionConeThreshold,
            pointEdgeAntialiasing: pointEdgeAntialiasing
        )
    }
}
#endif
