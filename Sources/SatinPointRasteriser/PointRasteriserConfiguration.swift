import Foundation
import simd

/// Rasterization strategy for resolving overlapping points per pixel.
public enum RenderMode: Int32, CaseIterable, Hashable, Sendable {
    /// Depth-tested color averaging (Σcolor/count) — the default, highest
    /// quality. All visible clouds contribute.
    case highQualityAverage = 0
    /// Nearest surviving point per pixel (no averaging). Single cloud only (the
    /// first visible cloud). Uses a single 64-bit packed-atomic pass on Apple9+
    /// hardware, or a portable two-pass 32-bit fallback.
    case nearestPoint = 1
}

/// Raw shader-side footprint mode. Internal: the public knob is ``PointSizing``,
/// which this (plus the scale/min/max trio) is derived from at the rasteriser's
/// single uniform push point. The raw values match the Metal
/// `pointFootprintRadius` `pointSizeMode` branch (0 = screen space, 1 = world).
enum PointSizeMode: Int32, CaseIterable, Hashable, Sendable {
    case screenSpace = 0
    case worldSpace = 1
}

/// How a point's screen footprint (splat **diameter**) is derived.
///
/// The two cases carry exactly the parameters their mode uses, so a knob that
/// can't affect the picture isn't representable: screen-space sizing has no
/// pixel band (there is no depth-varying size to bound), and world-space sizing
/// always has one.
///
/// - Important: whichever case is used, the raster shaders cap the resulting
///   footprint **radius at 16 px** — a ~33 px disc (`pointFootprintRadius` in
///   `Common.metal`). Asking for a larger diameter silently clamps there;
///   supersample with ``PointRasteriser/renderScale`` if you need finer edges on
///   big splats rather than a bigger cap.
public enum PointSizing: Sendable, Hashable {
    /// Fixed on-screen diameter in pixels, depth-independent — every point is
    /// the same size no matter how far away it is, under both perspective and
    /// orthographic projections.
    case screenSpace(pixels: Float)
    /// World-space sphere radius (scene units) projected to pixels, so points
    /// shrink with distance, clamped to the `minimumPixels ... maximumPixels`
    /// band to bound the near/far extremes. The lower bound is floored at 1 px
    /// by the shader.
    case worldSpace(radius: Float, minimumPixels: Float = 1, maximumPixels: Float = 5)
}

extension PointSizing {
    /// The four shader uniforms this sizing resolves to, **before**
    /// ``PointRasteriser/renderScale`` is applied (see
    /// `PointRasteriser.pointSizeUniforms`, the only caller).
    ///
    /// `.screenSpace` feeds `pixels` through as the scale and leaves the band at
    /// `1 ... pixels`; the screen-space branch of `pointFootprintRadius` ignores
    /// the band entirely, so those two values are inert placeholders that keep
    /// the uniform block fully written.
    var uniforms: (mode: PointSizeMode, scale: Float, minimumPixels: Float, maximumPixels: Float) {
        switch self {
        case let .screenSpace(pixels):
            return (.screenSpace, pixels, 1, pixels)
        case let .worldSpace(radius, minimumPixels, maximumPixels):
            return (.worldSpace, radius, minimumPixels, maximumPixels)
        }
    }
}

/// Runtime configuration for a ``PointRasteriser`` (mirrors
/// Satin-ComputeRasteriser's `ComputeRasteriserConfiguration`).
///
/// Assigning it is pure data: the rasteriser pushes the derived uniforms to its
/// pass processors from a single point, run for each view applied by
/// ``PointRasteriser/encode(in:)`` or
/// ``PointRasteriser/update(renderContext:camera:viewport:index:)``, so a change
/// takes effect on the next frame it is driven. Conforms to `Equatable` so
/// re-assigning an unchanged configuration — a common per-frame pattern — costs
/// nothing.
///
/// Displacement / tint activation is deliberately **not** here: it belongs to
/// whichever ``DisplacementPass`` / ``TintPass`` most recently encoded (see
/// ``PointRasteriser/isDisplacementActive``), so rebuilding this struct from
/// scratch every frame cannot disturb it.
public struct PointRasteriserConfiguration: Sendable, Equatable {
    /// Rasterization strategy; see ``RenderMode``.
    public var renderMode: RenderMode
    /// Reduce within each simdgroup before hitting device atomics in the depth
    /// and color passes (one leader per distinct target pixel performs the
    /// combined max/add). Compile-time specialized via the `PR_SIMD_AGGREGATION`
    /// shader define; results are identical with it on or off (max/add are
    /// order-independent). Off by default: the raster passes are bandwidth-bound
    /// on the LOD buffers, so aggregation measures as a wash (within ±3%) at
    /// every point size and render scale on Apple9-class GPUs, and the plain
    /// path is the simpler, non-divergent copy of the raster logic. Not yet
    /// re-measured on pre-Apple9 hardware, where atomic throughput matters more.
    public var enableSimdAggregation: Bool
    /// Footprint sizing; see ``PointSizing``.
    public var pointSizing: PointSizing
    /// Frustum-cull each source batch's AABB in the LODSelect pass.
    public var enableFrustumCulling: Bool
    /// Continuous LOD master switch. When `false`, the LODSelect pass writes a
    /// sentinel threshold so every resident point survives regardless of level.
    public var enableCLOD: Bool
    /// Shifts the CLOD pixel-size ramp (higher = more detail kept). Ignored
    /// when ``enableCLOD`` is `false`.
    public var lodBias: Int
    /// Per-point hash dither on the CLOD keep-test (smooths the LOD boundary).
    public var enableLODDither: Bool
    /// Amortize LOD selection across frames: at most this many **source** points
    /// per cloud are compacted per frame, resuming from a persistent cursor, and
    /// the raster passes read the last *completed* sweep from a double-buffered
    /// LOD set. `0` (the default) full-sweeps every frame with no extra memory.
    /// The budget is approximate at batch granularity (whole batches are
    /// processed until it is exceeded). Enabling it costs **2× LOD memory** and
    /// leaves empty space at frame edges when the camera moves faster than a
    /// sweep completes (the reference's accepted tradeoff). The cloud's very
    /// first sweep always runs un-amortized so a freshly loaded cloud is not
    /// blank while its first sweep builds.
    public var lodPointsPerFrame: Int
    /// Color the composited output; the resolve writes `rgb` with alpha 0 where
    /// no cloud lands so the composite leaves the scene untouched there.
    public var backgroundColor: SIMD4<Float>
    /// Fraction the color pass nudges its depth test toward the camera, so a
    /// point exactly at the winning surface still contributes.
    public var depthTolerance: Float
    /// Enable the VAST 2011 screen-space occlusion operator in the merged
    /// reject+resolve pass, discarding far points that leak through gaps in a
    /// nearer surface. See ``rejectionConeThreshold``. Default `false` — opt in
    /// when leak-through of far points behind a nearer surface is objectionable.
    public var enablePointRejection: Bool
    /// Minimum empty-cone half-angle, in **radians**, for a point to be kept.
    /// A point is rejected when the largest eye-ward cone about it that is empty
    /// of closer neighbors is narrower than this. Meaningful range ~`0 … π/2`;
    /// higher values reject more aggressively. Ignored under an orthographic
    /// projection's parallel rays where the operator degenerates (the axis is a
    /// constant, so a nearer neighbor's angle still discriminates, but tune with
    /// care). Only applied when ``enablePointRejection`` is `true`.
    public var rejectionConeThreshold: Float
    /// Number of neighbor-average hole-fill iterations after resolve (0 = off).
    /// Each iteration expands valid color + depth into empty (α < 0.5) pixels.
    public var holeFillIterations: Int
    /// Debug: tint the color pass by source chunk instead of point color.
    public var colorizeChunks: Bool
    /// Debug: accumulate a constant per covered pixel so `count` reveals overdraw.
    public var colorizeOverdraw: Bool
    /// If `true`, the composite writes the cloud's per-pixel reverse-Z depth into
    /// the render pass depth attachment and depth-tests (`.greaterEqual`), so
    /// Satin meshes inter-occlude with the cloud. `false` = always-on-top overlay.
    public var writesSceneDepth: Bool
    /// Motion-blur shutter strength (0 = off).
    public var motionBlur: Float
    /// Maximum motion-blur sub-samples along the velocity vector.
    public var motionBlurSamples: Int
    /// Clamp on the motion-blur smear length in pixels.
    public var motionBlurMaxSpread: Float
    /// Analytic per-point edge antialiasing (high-quality-average mode only).
    /// When `true`, the color pass weights each splat pixel by its circular
    /// coverage — a ~1px soft edge — and the resolve emits that coverage as
    /// output alpha, so disc silhouettes composite smoothly over the scene
    /// instead of showing hard aliased edges. Independent of ``renderScale``
    /// supersampling and far cheaper. Routes the color pass through its
    /// per-point loop (skips the SIMD-aggregation fast path), a small throughput
    /// cost. Default `false`.
    public var pointEdgeAntialiasing: Bool

    /// Creates a configuration; defaults render the fixture clouds sensibly.
    // Parameter order intentionally matches Satin-ComputeRasteriser's
    // `ComputeRasteriserConfiguration.init` for the shared fields, with the
    // PointRasteriser-only additions appended at the end. Swift requires
    // provided arguments to follow declaration order even when all are
    // defaulted, so this ordering is what lets CR-style call sites (a subset of
    // labels in CR order) compile unchanged against PointRasteriser.
    public init(
        renderMode: RenderMode = .highQualityAverage,
        depthTolerance: Float = 0.01,
        backgroundColor: SIMD4<Float> = SIMD4<Float>(0, 0, 0, 0),
        enableFrustumCulling: Bool = true,
        lodBias: Int = 0,
        enableCLOD: Bool = true,
        enableLODDither: Bool = true,
        holeFillIterations: Int = 0,
        colorizeChunks: Bool = false,
        colorizeOverdraw: Bool = false,
        pointSizing: PointSizing = .screenSpace(pixels: 5),
        writesSceneDepth: Bool = true,
        motionBlur: Float = 0.0,
        motionBlurSamples: Int = 8,
        motionBlurMaxSpread: Float = 64.0,
        // PointRasteriser-only additions (appended so CR-style calls keep working):
        // SIMD-group pre-aggregation, amortized-LOD per-frame budget, and the
        // VAST 2011 point-rejection controls.
        enableSimdAggregation: Bool = false,
        lodPointsPerFrame: Int = 0,
        enablePointRejection: Bool = false,
        rejectionConeThreshold: Float = 0.5,
        pointEdgeAntialiasing: Bool = false
    ) {
        self.renderMode = renderMode
        self.enableSimdAggregation = enableSimdAggregation
        self.pointSizing = pointSizing
        self.enableFrustumCulling = enableFrustumCulling
        self.enableCLOD = enableCLOD
        self.lodBias = lodBias
        self.enableLODDither = enableLODDither
        self.lodPointsPerFrame = lodPointsPerFrame
        self.backgroundColor = backgroundColor
        self.depthTolerance = depthTolerance
        self.enablePointRejection = enablePointRejection
        self.rejectionConeThreshold = rejectionConeThreshold
        self.holeFillIterations = holeFillIterations
        self.colorizeChunks = colorizeChunks
        self.colorizeOverdraw = colorizeOverdraw
        self.writesSceneDepth = writesSceneDepth
        self.motionBlur = motionBlur
        self.motionBlurSamples = motionBlurSamples
        self.motionBlurMaxSpread = motionBlurMaxSpread
        self.pointEdgeAntialiasing = pointEdgeAntialiasing
    }

    /// Combinations that are *representable* but silently inert, as warnings.
    ///
    /// The rasteriser runs this once per configuration change and routes the
    /// result through ``PointRasteriser/diagnostics`` (deduplicated, so a config
    /// re-assigned every frame reports each warning once). Call it yourself if
    /// you want to surface the same warnings in a settings UI.
    ///
    /// Deliberately **not** a lint suite: it only covers combinations where one
    /// field provably cancels another, decidable from the configuration alone.
    /// Things needing runtime context — `.nearestPoint` with more than one
    /// visible cloud, ``enablePointRejection`` under an orthographic projection —
    /// are reported by the rasteriser at the point it can actually see them.
    public func validate() -> [PointRasteriserDiagnostic] {
        var out: [PointRasteriserDiagnostic] = []
        func warn(_ message: String) {
            out.append(PointRasteriserDiagnostic(severity: .warning, pass: Self.diagnosticPass, message: message))
        }

        if !enableCLOD, lodBias != 0 || !enableLODDither {
            warn("""
            enableCLOD is false, so lodBias (\(lodBias)) and enableLODDither \
            (\(enableLODDither)) do nothing — LODSelect writes a sentinel threshold \
            that keeps every resident point regardless of level. Enable CLOD, or \
            leave these at their defaults to say so.
            """)
        }

        if pointEdgeAntialiasing, enableSimdAggregation {
            warn("""
            pointEdgeAntialiasing routes the color pass through its per-point loop, \
            which bypasses the SIMD-aggregation fast path — enableSimdAggregation \
            has no effect while edge antialiasing is on.
            """)
        }

        if renderMode == .nearestPoint, pointEdgeAntialiasing {
            warn("""
            pointEdgeAntialiasing applies to the .highQualityAverage color pass only; \
            .nearestPoint writes one winner per pixel and has no coverage to weight, \
            so the flag is ignored in this render mode.
            """)
        }

        return out
    }

    /// The `pass` tag ``validate()``'s diagnostics carry.
    static let diagnosticPass = "Configuration"
}
