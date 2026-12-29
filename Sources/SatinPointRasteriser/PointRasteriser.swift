import Foundation
import Metal
import Satin
import simd

/// Compute point-cloud rasteriser implementing the Magnopus "LOD point cloud"
/// pipeline: LODSelect (full-sweep compaction) → finalize → clear → depth →
/// color → resolve → composite.
///
/// An `Object` subclass, so adding it to a Satin scene drives it each frame:
/// `RenderEncoder.draw` calls ``encode(in:)``, which takes the camera and
/// viewport from the submission's views and encodes the compute passes into
/// its command buffer. Outside a scene, drive it with
/// ``update(renderContext:camera:viewport:index:)`` + ``encode(_:)``. Composite
/// the resolved cloud over the scene with
/// ``draw(renderPassDescriptor:commandBuffer:)`` in a following pass.
///
/// Point clouds are children (``addPointCloud(_:)`` / ``removePointCloud(_:)``);
/// ``visiblePointClouds`` honors Object visibility. Each phase (LODSelect,
/// depth, color) runs across all visible clouds before the next, so occlusion
/// is independent of cloud order.
public final class PointRasteriser: Object, @unchecked Sendable {
    /// Runtime configuration; setting it to a *different* value re-pushes values
    /// to the pass processors (an unchanged re-assignment is a no-op).
    public var configuration: PointRasteriserConfiguration = .init() {
        didSet {
            // Callers commonly re-assign an unchanged configuration every frame;
            // re-pushing every uniform then is pure overhead.
            guard configuration != oldValue else { return }
            // Selection-affecting changes invalidate any in-flight amortized
            // sweep — restart it so the next completed sweep reflects the change.
            if configuration.enableCLOD != oldValue.enableCLOD
                || configuration.lodBias != oldValue.lodBias
                || configuration.enableLODDither != oldValue.enableLODDither {
                restartLODSweep()
            }
            // Uniforms are pushed from exactly one place — `pushFrameUniforms`,
            // driven by `update(...)`. This setter only marks them stale so the
            // camera-independent subset can be skipped on unchanged frames.
            configurationDirty = true
            for diagnostic in configuration.validate() { record(diagnostic) }
        }
    }

    /// Set by the ``configuration`` setter, cleared by ``pushFrameUniforms``:
    /// gates the camera-independent uniforms (which only a config change can
    /// alter) without gating the per-frame camera ones. Starts `true` so the
    /// first update pushes them.
    private var configurationDirty = true

    // MARK: - Effect activation (DisplacementPass / TintPass)

    /// Which pass instance currently owns each per-point effect. `nil` = the
    /// effect is off and the raster shaders skip its buffer entirely.
    ///
    /// Activation is **by pass identity**: a pass claims its slot on `encode`
    /// and releases it on `disable()` *only if it still holds it*, so a pass can
    /// never switch off an effect another pass turned on. The slot persists
    /// across frames until released or claimed by someone else — the same
    /// lifetime the old rasteriser-global `applyDisplacement` / `applyTint`
    /// config flags had, minus the ordering hazard.
    private var displacementSlot: ObjectIdentifier?
    private var tintSlot: ObjectIdentifier?
    /// ``TintPass/alphaIsCoverage`` of whichever pass holds ``tintSlot``,
    /// captured at claim time (the pass reads its own property each encode).
    private var tintSlotAlphaIsCoverage = false
    /// ``TintPass/occlusionThreshold`` of whichever pass holds ``tintSlot``,
    /// captured at claim time alongside ``tintSlotAlphaIsCoverage``.
    private var tintSlotOcclusionThreshold: Float = 0.5

    /// Whether a ``DisplacementPass`` currently drives this rasteriser's clouds.
    /// The depth + color passes read each cloud's `displacementBuffer` exactly
    /// while this is `true`.
    public var isDisplacementActive: Bool { displacementSlot != nil }
    /// Whether a ``TintPass`` currently drives this rasteriser's clouds.
    public var isTintActive: Bool { tintSlot != nil }
    /// Whether the **active** tint pass is in translucent-defocus
    /// (weighted-blended OIT) mode; see ``TintPass/alphaIsCoverage``.
    public var isTintAlphaCoverage: Bool { tintSlot != nil && tintSlotAlphaIsCoverage }
    /// Tint alpha at/above which a point stops occluding, from the **active** tint
    /// pass; see ``TintPass/occlusionThreshold``. Only meaningful while
    /// ``isTintAlphaCoverage``.
    public var tintOcclusionThreshold: Float { tintSlot != nil ? tintSlotOcclusionThreshold : 0.5 }

    /// Take ownership of `kind`'s effect slot for `owner`, displacing whoever
    /// held it. Called by the pass from its `encode`.
    func claimEffectSlot(_ kind: SketchPassKind, owner: ObjectIdentifier, alphaIsCoverage: Bool, occlusionThreshold: Float) {
        switch kind {
        case .displacement:
            displacementSlot = owner
        case .tint:
            tintSlot = owner
            tintSlotAlphaIsCoverage = alphaIsCoverage
            tintSlotOcclusionThreshold = occlusionThreshold
        }
    }

    /// Release `kind`'s effect slot — **only** if `owner` still holds it. Calling
    /// this from a pass that never claimed, or that has since been displaced, is
    /// a no-op, which is what makes per-frame `disable()` on idle passes safe.
    func releaseEffectSlot(_ kind: SketchPassKind, owner: ObjectIdentifier) {
        switch kind {
        case .displacement:
            guard displacementSlot == owner else { return }
            displacementSlot = nil
        case .tint:
            guard tintSlot == owner else { return }
            tintSlot = nil
            tintSlotAlphaIsCoverage = false
            tintSlotOcclusionThreshold = 0.5
        }
    }

    /// Abandon every cloud's in-flight LOD sweep and restart it from the first
    /// batch next frame. The front (last completed) sweep keeps rendering until
    /// the new one finishes. Call this on a camera teleport (fast cuts) so the
    /// stale front doesn't linger; selection-affecting config changes call it
    /// automatically.
    public func restartLODSweep() {
        for cloud in pointClouds { cloud.restartLODSweep() }
    }

    /// Resolved RGBA color (`.rgba8Unorm`, private). Alpha 0 where no cloud lands.
    /// Final composited RGBA color (post reject/resolve + hole fill). This is
    /// the texture ``draw(renderPassDescriptor:commandBuffer:)`` samples.
    public private(set) var outputTexture: MTLTexture?
    /// Final per-pixel reverse-Z NDC depth (`.r32Float`, private; 0 = no cloud),
    /// consistent with ``outputTexture`` after hole filling.
    public private(set) var depthTexture: MTLTexture?

    /// The active viewport's cache entry; every internal render target below
    /// reads through it (see ``CachedResources``).
    private var resources: CachedResources?

    private var pixelBuffer: MTLBuffer? { resources?.pixelBuffer }

    // Resolve targets ("A") + hole-fill ping-pong scratch ("B"), for color and
    // depth. Resolve always writes the A textures; hole fill alternates A/B and
    // the result is published to `outputTexture`/`depthTexture`. The B pair is
    // only touched when hole fill is enabled, so it is allocated on first use.
    private var resolveColorTexture: MTLTexture? { resources?.colorTexture }
    private var resolveDepthTexture: MTLTexture? { resources?.depthTexture }
    private var resolveColorTextureB: MTLTexture? {
        guard let resources else { return nil }
        if resources.colorTextureB == nil {
            resources.colorTextureB = makeOutputTexture(
                width: resources.width, height: resources.height,
                label: "\(label).ColorB[\(resources.width)x\(resources.height)]"
            )
        }
        return resources.colorTextureB
    }
    private var resolveDepthTextureB: MTLTexture? {
        guard let resources else { return nil }
        if resources.depthTextureB == nil {
            resources.depthTextureB = makeDepthTexture(
                width: resources.width, height: resources.height,
                label: "\(label).DepthB[\(resources.width)x\(resources.height)]"
            )
        }
        return resources.depthTextureB
    }

    /// The drawable (composite target) viewport, in pixels. Internal
    /// rasterisation buffers are sized to this × ``renderScale`` (see
    /// ``scaledPixelSize``); the composite resolves back down to this.
    private var viewport: SIMD4<Float> = .zero
    /// Drawable scale factor as handed to ``resize(size:scaleFactor:)``.
    ///
    /// Unlike ``viewport`` this is **not** self-healed in ``encode(in:)`` /
    /// ``update(renderContext:camera:viewport:index:)``, and can't be: Satin's
    /// `Context` carries no scale factor, `Renderer` never stores the one passed
    /// to its `resize`, and the only durable accessor (`MetalView.contentScaleFactor`)
    /// is a view-layer detail the rasteriser has no handle on. Skipping it is
    /// nonetheless harmless: its sole consumer is
    /// `PostProcessEncoder.resize(size:scaleFactor:)`, which forwards only the
    /// size and drops the scale factor — every internal buffer is sized from
    /// `viewport × renderScale` instead. Supersample with ``renderScale``.
    private var scaleFactor: Float = 1.0

    /// Supersampling factor for the internal point-rasterisation passes. The
    /// depth/color/resolve/hole-fill passes render at `viewport × renderScale`
    /// and the composite linearly resolves back down to the drawable — trading
    /// fill cost (≈`renderScale²` pixels + memory) for anti-aliased point
    /// edges. `1` (the default) renders at drawable resolution with no
    /// supersampling and is a no-op for every existing consumer. The
    /// composite's single bilinear tap resolves a 2× footprint exactly, so `2`
    /// is the quality sweet spot; higher factors keep costing `renderScale²`
    /// with diminishing resolve quality. Clamped to `≥ 1`.
    public var renderScale: Float = 1.0 {
        didSet {
            let clamped = max(1.0, renderScale)
            if clamped != renderScale { renderScale = clamped; return } // re-enters didSet, then falls through
            guard renderScale != oldValue else { return }
            resizeResources()
        }
    }

    /// Internal (supersampled) pixel dimensions = drawable viewport ×
    /// ``renderScale``, rounded. Both the resource buffers and the per-frame
    /// `screenSize` derive from this single source so they always agree.
    private var scaledPixelSize: (width: Int, height: Int) {
        let s = max(1.0, renderScale)
        return (max(0, Int((viewport.z * s).rounded())),
                max(0, Int((viewport.w * s).rounded())))
    }

    // Per-viewport resource cache (LRU cap 4), keyed by integer pixel size, so
    // alternating render sizes (e.g. live drawable vs. offline target) don't
    // reallocate the pixel buffer + textures every frame. A reference type so
    // the mode-specific members can be filled in lazily through the entry the
    // rasteriser currently holds.
    private final class CachedResources {
        let width: Int
        let height: Int
        let pixelBuffer: MTLBuffer
        let colorTexture: MTLTexture
        let depthTexture: MTLTexture
        // Hole-fill ping-pong scratch; nil until `holeFillIterations > 0`.
        var colorTextureB: MTLTexture?
        var depthTextureB: MTLTexture?
        // Nearest-mode scratch: 64-bit winner (Apple9 path) + uint depth/index
        // (both paths converge here for the shared nearest reject+resolve).
        // nil until nearest-point rendering or picking asks for them.
        var nearestWinnerBuffer: MTLBuffer?
        var nearestDepthBuffer: MTLBuffer?
        var nearestIndexBuffer: MTLBuffer?

        init(width: Int, height: Int, pixelBuffer: MTLBuffer, colorTexture: MTLTexture, depthTexture: MTLTexture) {
            self.width = width
            self.height = height
            self.pixelBuffer = pixelBuffer
            self.colorTexture = colorTexture
            self.depthTexture = depthTexture
        }
    }
    private var resourceCache: [SIMD2<Int32>: CachedResources] = [:]
    private var resourceCacheLRU: [SIMD2<Int32>] = []
    private static let resourceCacheCap = 4

    // Nearest-mode scratch for the active viewport, allocated on first use.
    private var nearestWinnerBuffer: MTLBuffer? {
        guard let resources else { return nil }
        if resources.nearestWinnerBuffer == nil {
            resources.nearestWinnerBuffer = makeNearestBuffer(
                resources, stride: MemoryLayout<UInt64>.stride,
                label: "\(label).NearestWinner[\(resources.width)x\(resources.height)]"
            )
        }
        return resources.nearestWinnerBuffer
    }
    private var nearestDepthBuffer: MTLBuffer? {
        guard let resources else { return nil }
        if resources.nearestDepthBuffer == nil {
            resources.nearestDepthBuffer = makeNearestBuffer(
                resources, stride: MemoryLayout<UInt32>.stride,
                label: "\(label).NearestDepth[\(resources.width)x\(resources.height)]"
            )
        }
        return resources.nearestDepthBuffer
    }
    private var nearestIndexBuffer: MTLBuffer? {
        guard let resources else { return nil }
        if resources.nearestIndexBuffer == nil {
            resources.nearestIndexBuffer = makeNearestBuffer(
                resources, stride: MemoryLayout<UInt32>.stride,
                label: "\(label).NearestIndex[\(resources.width)x\(resources.height)]"
            )
        }
        return resources.nearestIndexBuffer
    }

    private func makeNearestBuffer(_ resources: CachedResources, stride: Int, label: String) -> MTLBuffer? {
        let buffer = context.device.makeBuffer(
            length: resources.width * resources.height * stride,
            options: .storageModePrivate
        )
        buffer?.label = label
        return buffer
    }

    /// GPU capability probe, gating the Apple9+ 64-bit nearest fast path.
    public let capabilities: RasteriserCapabilities

    // MARK: - Diagnostics

    /// Non-fatal setup/usage problems detected so far — oldest first, each unique
    /// `(severity, pass, message)` recorded at most once for the rasteriser's
    /// lifetime, capped at 64 entries (later ones still reach ``onDiagnostic``).
    ///
    /// **Empty after the first ``encode(in:)`` / ``encode(_:)`` means everything compiled and every
    /// uniform found its kernel parameter.** A kernel-name mismatch, a shader
    /// that failed to compile, or a mistyped uniform name otherwise renders as a
    /// black screen or a dead knob with no other signal, so check this instead of
    /// guessing.
    public private(set) var diagnostics: [PointRasteriserDiagnostic] = []

    /// Called once per unique diagnostic, as it is detected — i.e. on whatever
    /// thread called ``encode(in:)``, ``update(renderContext:camera:viewport:index:)``
    /// or ``encode(_:)``, typically the render thread. Hop to your own actor before
    /// touching UI state, and keep the callback cheap.
    public var onDiagnostic: ((PointRasteriserDiagnostic) -> Void)?

    /// Dedup key set — a diagnostic is a repeatable *condition*, so without this
    /// a broken pass would append an entry (and fire the callback) every frame.
    private var seenDiagnostics: Set<PointRasteriserDiagnostic> = []
    private static let diagnosticsCap = 64

    /// Record a diagnostic, deduplicated. The seam every pass/component reports
    /// through; ``BasePointRasteriserProcessor`` reaches it via its injected sink.
    func reportDiagnostic(_ severity: PointRasteriserDiagnostic.Severity, pass: String, _ message: String) {
        record(PointRasteriserDiagnostic(severity: severity, pass: pass, message: message))
    }

    private func record(_ diagnostic: PointRasteriserDiagnostic) {
        guard seenDiagnostics.insert(diagnostic).inserted else { return }
        // Keep the *first* 64: these are setup problems, so the earliest ones are
        // the root causes. The callback still sees everything.
        if diagnostics.count < Self.diagnosticsCap { diagnostics.append(diagnostic) }
        onDiagnostic?(diagnostic)
    }

    /// Point a pass processor's diagnostic sink back here (weakly — the
    /// rasteriser owns its processors), and hand it the pass timer so the
    /// encoder it creates can be timestamped. Every processor below is
    /// constructed through this, so none of them can fail silently or go
    /// missing from the timing table.
    private func withDiagnostics<P: BasePointRasteriserProcessor>(_ processor: P) -> P {
        processor.diagnosticSink = { [weak self] diagnostic in self?.record(diagnostic) }
        processor.passTimer = timingRecorder
        return processor
    }

    // MARK: - Per-pass GPU timing

    /// Sampling machinery for ``isPassTimingEnabled``. Cheap to build (it probes
    /// the device and allocates three small counter sample buffers once), and
    /// completely inert until timing is switched on.
    private lazy var timingRecorder: PassTimingRecorder = {
        let recorder = PassTimingRecorder(device: context.device)
        recorder.labelPrefix = "\(label)."
        return recorder
    }()

    /// Sample per-pass GPU timestamps at every internal encoder's stage
    /// boundaries. **Default `false`, and while off it costs one `Bool` test per
    /// encoder** — no descriptors, no allocation, no change to dispatch types or
    /// encoder ordering.
    ///
    /// Setting it `true` on a device without
    /// `MTLCounterSamplingPoint.atStageBoundary` support leaves it `false` and
    /// records a warning in ``diagnostics``.
    ///
    /// - Note: results are only available **after the command buffer completes**,
    ///   so ``lastPassTimings`` lags the frame you are encoding by at least one
    ///   frame. Use ``onPassTimings`` if you need them as they land.
    public var isPassTimingEnabled: Bool {
        get { timingRecorder.isEnabled }
        set {
            timingRecorder.isEnabled = newValue
            if newValue, !timingRecorder.isEnabled, let reason = timingRecorder.unsupportedReason {
                reportDiagnostic(.warning, pass: label, reason)
            }
        }
    }

    /// Per-pass GPU times for the most recently **completed** frame, in encode
    /// order, or empty while ``isPassTimingEnabled`` is off / before the first
    /// timed command buffer completes. See ``PassTimings``.
    public var lastPassTimings: [PassTimings] { timingRecorder.snapshot }

    /// Called with each timed frame's per-pass GPU times as the command buffer
    /// completes — i.e. on Metal's completion-handler thread, **not** the render
    /// thread. Hop to your own actor before touching UI state.
    public var onPassTimings: (([PassTimings]) -> Void)? {
        get { timingRecorder.onTimings }
        set { timingRecorder.onTimings = newValue }
    }

    /// Bumped by every view applied — each of ``encode(in:)``'s views, or a
    /// ``update(renderContext:camera:viewport:index:)``; `0` means the
    /// rasteriser has never been driven.
    private var updateToken: UInt64 = 0

    /// `encode` before the *first* `update` means the view/projection matrices are
    /// still identity and the viewport is whatever `resize` left behind: nothing
    /// will draw. Several encodes after a single update are legitimate (the bench
    /// does exactly that), so only the never-updated case is reported.
    private func reportMissingUpdateIfNeeded() {
        guard updateToken == 0 else { return }
        reportDiagnostic(.error, pass: label, """
        encode(_:) was called before update(renderContext:camera:viewport:index:) \
        (or encode(in:) got a submission with no views) — view/projection are identity \
        and the viewport is unset, so nothing will draw. Call update(...) each frame \
        before encode(...), or add the rasteriser to a Satin scene so the renderer \
        drives it through encode(in:).
        """)
    }

    /// Shader hot-reload for the pass processors. Each `live` processor spins up
    /// a `MetalFileCompiler` filesystem watcher over its pipeline directory —
    /// useful while iterating on the kernels, pure overhead in a shipping build,
    /// so it follows the build configuration.
    #if DEBUG
    private static let liveShaders = true
    #else
    private static let liveShaders = false
    #endif

    private lazy var lodSelectProcessor = withDiagnostics(LODSelectProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    // Direct path (clouds drawn straight from their source buffers).
    private lazy var directCullProcessor = withDiagnostics(DirectCullProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directDepthProcessor = withDiagnostics(DirectDepthProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directColorProcessor = withDiagnostics(DirectColorProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directNearestWinner64Processor = withDiagnostics(DirectNearestWinner64Processor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directNearestDepthProcessor = withDiagnostics(DirectNearestDepthProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directNearestIndexProcessor = withDiagnostics(DirectNearestIndexProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var directNearestRasterProcessors: [DirectNearestRasterProcessor] = [
        directNearestWinner64Processor, directNearestDepthProcessor, directNearestIndexProcessor,
    ]
    private lazy var lodFinalizeProcessor = withDiagnostics(LODDispatchFinalizeProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var clearProcessor = withDiagnostics(ClearProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var depthProcessor = withDiagnostics(DepthPassProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var colorProcessor = withDiagnostics(ColorPassProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var resolveProcessor = withDiagnostics(ResolveProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var holeFillProcessor = withDiagnostics(HoleFillProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))

    // Nearest-point mode.
    private lazy var nearestWinner64Processor = withDiagnostics(NearestWinner64Processor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var nearestSplitProcessor = withDiagnostics(NearestSplitProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var nearestDepthProcessor = withDiagnostics(NearestDepthProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var nearestIndexProcessor = withDiagnostics(NearestIndexProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))
    private lazy var nearestResolveProcessor = withDiagnostics(NearestResolveProcessor(device: context.device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: Self.liveShaders))

    /// The three nearest raster processors that share the projection /
    /// point-size uniforms, hoisted so the per-frame push isn't rebuilding an
    /// array literal (and its existential boxes) every call.
    private lazy var nearestRasterProcessors: [NearestRasterProcessor] = [
        nearestWinner64Processor, nearestDepthProcessor, nearestIndexProcessor,
    ]

    // Tracks the SIMD-aggregation define currently compiled into depth/color, so
    // toggling `configuration.enableSimdAggregation` only recompiles on change.
    private var simdAggregationCompiled: Bool?

    private lazy var postMaterial: SourceMaterial = {
        let material = SourceMaterial(
            context: context,
            pipelineURL: PointRasteriserResources.pipelinesURL.appendingPathComponent("PointRasteriserPost.metal"),
            live: true
        )
        material.label = "PointRasteriserPost"
        material.lighting = false
        material.depthWriteEnabled = false
        material.depthCompareFunction = .always
        material.blending = .alpha
        return material
    }()

    private lazy var postProcessor = PostProcessEncoder(
        label: "PointRasteriserPostProcessor",
        context: context,
        material: postMaterial,
        colorLoadAction: .load
    )

    private lazy var postDepthMaterial: SourceMaterial = {
        let material = SourceMaterial(
            context: context,
            pipelineURL: PointRasteriserResources.pipelinesURL.appendingPathComponent("PointRasteriserPost.metal"),
            live: true
        )
        material.label = "PointRasteriserPostDepth"
        material.lighting = false
        material.depthWriteEnabled = true
        material.depthCompareFunction = .greaterEqual
        material.blending = .alpha
        return material
    }()

    private lazy var postDepthProcessor = PostProcessEncoder(
        label: "PointRasteriserPostDepthProcessor",
        context: context,
        material: postDepthMaterial,
        colorLoadAction: .load
    )

    /// - Parameter use64BitAtomics: Overrides the Apple9 capability probe for the
    ///   nearest-point fast path (pass `false` to force the portable two-pass
    ///   fallback, e.g. for testing or on drivers that misreport the feature).
    public init(context: Context, label: String = "PointRasteriser", use64BitAtomics: Bool? = nil) {
        capabilities = RasteriserCapabilities(device: context.device, use64BitAtomics: use64BitAtomics)
        super.init(context: context, label: label)
    }

    public required init(from decoder: any Decoder) throws {
        fatalError("init(from:) has not been implemented")
    }

    @discardableResult
    public func addPointCloud(_ cloud: PointRasteriserPointCloud) -> PointRasteriserPointCloud {
        add(cloud)
        return cloud
    }

    public func removePointCloud(_ cloud: PointRasteriserPointCloud) {
        remove(cloud)
    }

    /// All point clouds in the subtree (not just direct children).
    public var pointClouds: [PointRasteriserPointCloud] {
        var out: [PointRasteriserPointCloud] = []
        func collect(_ object: Object) {
            for child in object.children {
                if let cloud = child as? PointRasteriserPointCloud { out.append(cloud) }
                collect(child)
            }
        }
        collect(self)
        return out
    }

    /// Subtree clouds whose own `visible` and every ancestor up to here is visible.
    public var visiblePointClouds: [PointRasteriserPointCloud] {
        var out: [PointRasteriserPointCloud] = []
        func collect(_ object: Object, ancestorsVisible: Bool) {
            for child in object.children {
                let chainVisible = ancestorsVisible && child.visible
                if let cloud = child as? PointRasteriserPointCloud, chainVisible {
                    out.append(cloud)
                }
                collect(child, ancestorsVisible: chainVisible)
            }
        }
        collect(self, ancestorsVisible: true)
        return out
    }

    public func resize(size: (width: Float, height: Float), scaleFactor: Float = 1.0) {
        let nextViewport = SIMD4<Float>(0, 0, size.width, size.height)
        guard nextViewport != viewport || scaleFactor != self.scaleFactor else { return }
        viewport = nextViewport
        self.scaleFactor = scaleFactor
        resizeResources()
    }

    public override func setup() {
        super.setup()
        for diagnostic in configuration.validate() { record(diagnostic) }
        if viewport.z > 0, viewport.w > 0 {
            resizeResources()
        }
    }

    /// Satin's per-frame GPU hook: runs when the rasteriser is in a scene drawn
    /// by a `RenderEncoder` (or any submission given a preparation command
    /// buffer), after every object's `update()` and before any pass draws.
    ///
    /// Applies each of the submission's views in order — the camera state and
    /// viewport the old per-view `update(renderContext:camera:viewport:index:)`
    /// hook used to deliver — then encodes the compute pipeline into
    /// `context.commandBuffer`. As before, with several views (stereo) the last
    /// one drives the single encode. Motion-blur camera velocity uses each
    /// view's `previousViewProjectionMatrix`, which Satin tracks per camera.
    public override func encode(in context: EncodingContext) throws {
        try super.encode(in: context)
        lastFrame = context.frame
        for (index, view) in context.views.enumerated() {
            applyView(
                viewMatrix: view.viewMatrix,
                projectionMatrix: view.projectionMatrix,
                viewport: view.viewport,
                previousViewProjection: view.previousViewProjectionMatrix,
                cameraKey: viewSlotKey(index)
            )
        }
        try encode(context.commandBuffer)
    }

    /// Drive the rasteriser for one view **outside** a Satin scene — offscreen
    /// renders, benchmarks, tests. Call it each frame before ``encode(_:)``.
    ///
    /// When the rasteriser is in a scene drawn by a `RenderEncoder`, Satin calls
    /// ``encode(in:)`` instead, which applies the submission's views itself, so
    /// there's no need to call this. `renderContext` and `index` are unused;
    /// they keep the signature of the Satin hook this replaced.
    public func update(renderContext: Context, camera: Camera, viewport: simd_float4, index: Int) {
        let camKey = ObjectIdentifier(camera)
        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let prevVP = previousViewProjection[camKey] ?? viewProjection
        applyView(
            viewMatrix: camera.viewMatrix,
            projectionMatrix: camera.projectionMatrix,
            viewport: viewport,
            previousViewProjection: prevVP,
            cameraKey: camKey
        )
        previousViewProjection[camKey] = viewProjection
    }

    /// The per-view state both drive paths share: viewport (→ resource resize),
    /// LODSelect skip key, frame uniforms and each cloud's file transforms.
    private func applyView(
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        viewport: simd_float4,
        previousViewProjection prevVP: simd_float4x4,
        cameraKey: ObjectIdentifier
    ) {
        // Before the visibility guard: the rasteriser *was* driven this frame, and
        // an invisible-but-driven rasteriser must not look un-driven to `encode`.
        updateToken &+= 1
        guard visible else { return }
        if self.viewport.z != viewport.z || self.viewport.w != viewport.w {
            self.viewport = viewport
            resizeResources()
        }

        let viewProjection = projectionMatrix * viewMatrix
        // Rasterisation runs at the supersampled internal resolution.
        let (scaledWidth, scaledHeight) = scaledPixelSize
        let screenSize = SIMD2<UInt32>(UInt32(scaledWidth), UInt32(scaledHeight))

        // Stash the selection-affecting camera state so `encode` can build the
        // full-sweep LODSelect skip key (see ``LODSelectKey``).
        selectionViewMatrix = viewMatrix
        selectionProjectionMatrix = projectionMatrix
        selectionScreenSize = screenSize

        pushFrameUniforms(viewMatrix: viewMatrix, projectionMatrix: projectionMatrix, screenSize: screenSize)

        // Keyed per camera (manual path) or per view slot (Satin path) so stereo
        // keeps each eye's prev-displacement / select state apart.
        currentCameraKey = cameraKey
        for cloud in visiblePointClouds {
            cloud.updateFiles(viewProjection: viewProjection, modelMatrix: cloud.worldMatrix, prevViewProjection: prevVP)
        }
    }

    /// `encode(in:)` sees views, not cameras, so per-view state is keyed by the
    /// view's index in the submission. One stable sentinel object per index
    /// gives those keys the same `ObjectIdentifier` type the camera-keyed
    /// manual path uses (and ``PointRasteriserPointCloud/prevDisplacementBuffers``
    /// exposes).
    private final class ViewSlot {}
    private var viewSlots: [ViewSlot] = []
    private func viewSlotKey(_ index: Int) -> ObjectIdentifier {
        while viewSlots.count <= index { viewSlots.append(ViewSlot()) }
        return ObjectIdentifier(viewSlots[index])
    }

    /// The frame of the most recent ``encode(in:)``, handed to the composite's
    /// post-process draw (Satin uses it only for motion history, which a
    /// full-screen quad under a fixed orthographic camera doesn't have).
    /// `.zero` when the rasteriser is driven manually.
    private var lastFrame: FrameTime = .zero

    /// ``PointRasteriserConfiguration/pointSizing`` resolved to the four shader
    /// uniforms, with the pixel-valued ones multiplied by ``renderScale``.
    ///
    /// Footprints are specified in *drawable* pixels: the clamp band scales with
    /// `renderScale` to hold the on-screen footprint constant, and so does the
    /// screen-space diameter. A world-space radius is a scene-unit length and is
    /// left alone — the already-scaled `screenSize` carries the resolution
    /// through the projection.
    /// `internal` so the derivation (including the `renderScale` multiplication,
    /// which used to differ between the two push sites) can be pinned by a test.
    var pointSizeUniforms: (mode: PointSizeMode, scale: Float, minimum: Float, maximum: Float) {
        let s = max(1.0, renderScale)
        let sizing = configuration.pointSizing.uniforms
        return (
            mode: sizing.mode,
            scale: sizing.mode == .screenSpace ? sizing.scale * s : sizing.scale,
            minimum: sizing.minimumPixels * s,
            maximum: sizing.maximumPixels * s
        )
    }

    /// The **single** place configuration-derived uniforms reach the pass
    /// processors, called once per applied view (``encode(in:)`` /
    /// ``update(renderContext:camera:viewport:index:)``) and from nowhere else.
    ///
    /// Before 0.2.0 this was split between `update()` and a separate
    /// `applyConfiguration()` run from the ``configuration`` setter, and the two
    /// had drifted: the setter pushed **unscaled** point sizes, so under
    /// `renderScale > 1` any config change landed a frame of wrong footprints if
    /// anything encoded before the next update. One push point makes that class
    /// of drift unrepresentable.
    private func pushFrameUniforms(viewMatrix: simd_float4x4, projectionMatrix: simd_float4x4, screenSize: SIMD2<UInt32>) {
        // Camera-independent uniforms: only a configuration change can alter
        // them, so skip the (string-keyed) re-push on unchanged frames.
        if configurationDirty {
            configurationDirty = false
            resolveProcessor.backgroundColor = configuration.backgroundColor
            nearestResolveProcessor.backgroundColor = configuration.backgroundColor
        }

        let pointSize = pointSizeUniforms

        lodSelectProcessor.screenSize = screenSize
        lodSelectProcessor.viewMatrix = viewMatrix
        lodSelectProcessor.projectionMatrix = projectionMatrix
        lodSelectProcessor.enableFrustumCulling = configuration.enableFrustumCulling
        lodSelectProcessor.lodBias = configuration.lodBias
        lodSelectProcessor.enableCLOD = configuration.enableCLOD
        lodSelectProcessor.lodDither = configuration.enableLODDither

        // Built on first use, so a scene without direct clouds never compiles
        // the direct kernels.
        let hasDirectClouds = pointClouds.contains(where: \.rasterisesDirectly)
        if hasDirectClouds {
            directCullProcessor.screenSize = screenSize
            directCullProcessor.viewMatrix = viewMatrix
            directCullProcessor.projectionMatrix = projectionMatrix
            directCullProcessor.enableFrustumCulling = configuration.enableFrustumCulling
            directCullProcessor.lodBias = configuration.lodBias
            directCullProcessor.enableCLOD = configuration.enableCLOD
        }

        let invProjection = projectionMatrix.inverse
        // projectionMatrix[3][3] == 1 for orthographic, 0 for perspective.
        let isOrthographic = projectionMatrix[3][3] == 1.0

        // Only the active mode's processors are encoded this frame, so only they
        // need their (string-keyed) uniforms re-pushed. A mode switch always goes
        // through another `update()` before the next `encode()`, so the newly
        // active path is fully configured before it is first dispatched.
        if configuration.renderMode == .nearestPoint {
            // Nearest-mode processors share the projection / point-size uniforms.
            for processor in nearestRasterProcessors {
                processor.screenSize = screenSize
                processor.viewMatrix = viewMatrix
                processor.projectionMatrix = projectionMatrix
                processor.pointSizeMode = pointSize.mode
                processor.minimumPointSize = pointSize.minimum
                processor.maximumPointSize = pointSize.maximum
                processor.pointSizeScale = pointSize.scale
            }
            if hasDirectClouds {
                for processor in directNearestRasterProcessors {
                    copyProjectionUniforms(from: nearestWinner64Processor, to: processor)
                    processor.lodDither = configuration.enableLODDither
                }
            }
            nearestResolveProcessor.invProjectionMatrix = invProjection
            nearestResolveProcessor.enablePointRejection = configuration.enablePointRejection
            nearestResolveProcessor.rejectionConeThreshold = configuration.rejectionConeThreshold
            nearestResolveProcessor.depthTolerance = configuration.depthTolerance
            nearestResolveProcessor.isOrthographic = isOrthographic
        } else {
            depthProcessor.screenSize = screenSize
            depthProcessor.viewMatrix = viewMatrix
            depthProcessor.projectionMatrix = projectionMatrix
            depthProcessor.pointSizeMode = pointSize.mode
            depthProcessor.minimumPointSize = pointSize.minimum
            depthProcessor.maximumPointSize = pointSize.maximum
            depthProcessor.pointSizeScale = pointSize.scale

            colorProcessor.screenSize = screenSize
            colorProcessor.viewMatrix = viewMatrix
            colorProcessor.projectionMatrix = projectionMatrix
            colorProcessor.pointSizeMode = pointSize.mode
            colorProcessor.minimumPointSize = pointSize.minimum
            colorProcessor.maximumPointSize = pointSize.maximum
            colorProcessor.pointSizeScale = pointSize.scale
            colorProcessor.depthTolerance = configuration.depthTolerance
            colorProcessor.colorizeChunks = configuration.colorizeChunks
            colorProcessor.colorizeOverdraw = configuration.colorizeOverdraw
            colorProcessor.antialiasEdges = configuration.pointEdgeAntialiasing

            // Per-point feature flags, derived from *slot occupancy* — whichever
            // DisplacementPass/TintPass currently holds the slot (see
            // ``isDisplacementActive``). Identical on depth + color so occlusion
            // agrees.
            let motionBlurOn = configuration.motionBlur > 0
            let coverage = isTintAlphaCoverage || motionBlurOn
            depthProcessor.applyDisplacement = isDisplacementActive
            depthProcessor.applyTint = isTintActive
            depthProcessor.tintAlphaIsCoverage = isTintAlphaCoverage
            depthProcessor.tintOcclusionThreshold = tintOcclusionThreshold
            colorProcessor.applyDisplacement = isDisplacementActive
            colorProcessor.applyTint = isTintActive
            colorProcessor.tintAlphaIsCoverage = isTintAlphaCoverage
            colorProcessor.tintOcclusionThreshold = tintOcclusionThreshold
            colorProcessor.motionBlur = configuration.motionBlur
            colorProcessor.motionBlurSamples = configuration.motionBlurSamples
            colorProcessor.motionBlurMaxSpread = configuration.motionBlurMaxSpread

            resolveProcessor.invProjectionMatrix = invProjection
            resolveProcessor.enablePointRejection = configuration.enablePointRejection
            resolveProcessor.rejectionConeThreshold = configuration.rejectionConeThreshold
            resolveProcessor.depthTolerance = configuration.depthTolerance
            resolveProcessor.isOrthographic = isOrthographic
            resolveProcessor.coverageEnabled = coverage
            resolveProcessor.edgeAntialias = configuration.pointEdgeAntialiasing

            applySimdAggregationDefine()

            if hasDirectClouds {
                copyProjectionUniforms(from: depthProcessor, to: directDepthProcessor)
                directDepthProcessor.applyDisplacement = depthProcessor.applyDisplacement
                directDepthProcessor.applyTint = depthProcessor.applyTint
                directDepthProcessor.tintAlphaIsCoverage = depthProcessor.tintAlphaIsCoverage
                directDepthProcessor.tintOcclusionThreshold = depthProcessor.tintOcclusionThreshold
                directDepthProcessor.lodDither = configuration.enableLODDither

                copyProjectionUniforms(from: colorProcessor, to: directColorProcessor)
                directColorProcessor.depthTolerance = colorProcessor.depthTolerance
                directColorProcessor.colorizeChunks = colorProcessor.colorizeChunks
                directColorProcessor.colorizeOverdraw = colorProcessor.colorizeOverdraw
                directColorProcessor.antialiasEdges = colorProcessor.antialiasEdges
                directColorProcessor.applyDisplacement = colorProcessor.applyDisplacement
                directColorProcessor.applyTint = colorProcessor.applyTint
                directColorProcessor.tintAlphaIsCoverage = colorProcessor.tintAlphaIsCoverage
                directColorProcessor.tintOcclusionThreshold = colorProcessor.tintOcclusionThreshold
                directColorProcessor.motionBlur = colorProcessor.motionBlur
                directColorProcessor.motionBlurSamples = colorProcessor.motionBlurSamples
                directColorProcessor.motionBlurMaxSpread = colorProcessor.motionBlurMaxSpread
                directColorProcessor.lodDither = configuration.enableLODDither
            }
        }
    }

    private func copyProjectionUniforms(from source: PointProjectionProcessor, to target: PointProjectionProcessor) {
        target.screenSize = source.screenSize
        target.viewMatrix = source.viewMatrix
        target.projectionMatrix = source.projectionMatrix
        target.pointSizeMode = source.pointSizeMode
        target.minimumPointSize = source.minimumPointSize
        target.maximumPointSize = source.maximumPointSize
        target.pointSizeScale = source.pointSizeScale
    }

    /// Last frame's `projection · view` per camera (stereo → one per eye), for
    /// motion-blur camera velocity.
    private var previousViewProjection: [ObjectIdentifier: simd_float4x4] = [:]
    /// Camera key from the most recent `update`, to pick the matching per-eye
    /// previous-displacement buffer in `encode`.
    private var currentCameraKey: ObjectIdentifier?

    // Selection-affecting camera state stashed by `update`, consumed by `encode`
    // to build the full-sweep LODSelect skip key.
    private var selectionViewMatrix = matrix_identity_float4x4
    private var selectionProjectionMatrix = matrix_identity_float4x4
    private var selectionScreenSize = SIMD2<UInt32>.zero

    /// Everything the LODSelect kernel reads that decides which points survive
    /// (frustum + precision level + CLOD threshold + dither). In full-sweep mode
    /// (`lodPointsPerFrame == 0`), when a cloud's key is unchanged from its last
    /// completed select — and it already has front data — the select + finalize
    /// dispatches are skipped and the existing front LOD set is reused. The test
    /// is exact (literal `==`, float-equal matrices): any difference re-runs.
    private struct LODSelectKey: Equatable {
        var viewMatrix: simd_float4x4
        var projectionMatrix: simd_float4x4
        var worldMatrix: simd_float4x4        // cloud transform → file.transform·world
        var screenSize: SIMD2<UInt32>
        var enableFrustumCulling: Bool
        var lodBias: Int
        var enableCLOD: Bool
        var enableLODDither: Bool
        var contentGeneration: UInt64
    }

    /// Per (cloud, camera) last-completed-select key. Keyed by both so a stereo
    /// or multi-camera setup keeps a key per eye rather than thrashing one.
    private struct SelectMapKey: Hashable { let cloud: ObjectIdentifier; let camera: ObjectIdentifier }
    private var lastLODSelectKeys: [SelectMapKey: LODSelectKey] = [:]

    /// Number of clouds whose LODSelect was **skipped** last `encode` (front set
    /// reused because nothing selection-affecting changed). Full-sweep mode only.
    public private(set) var lodSelectSkippedLastFrame = 0
    /// Number of clouds whose LODSelect actually **ran** last `encode`.
    public private(set) var lodSelectRanLastFrame = 0

    private func lodSelectKey(for cloud: PointRasteriserPointCloud) -> LODSelectKey {
        LODSelectKey(
            viewMatrix: selectionViewMatrix,
            projectionMatrix: selectionProjectionMatrix,
            worldMatrix: cloud.worldMatrix,
            screenSize: selectionScreenSize,
            enableFrustumCulling: configuration.enableFrustumCulling,
            lodBias: configuration.lodBias,
            enableCLOD: configuration.enableCLOD,
            enableLODDither: configuration.enableLODDither,
            contentGeneration: cloud.contentGeneration
        )
    }

    /// (Re)compile the depth/color kernels with or without the
    /// `PR_SIMD_AGGREGATION` define to match ``PointRasteriserConfiguration/enableSimdAggregation``.
    /// Only recompiles when the flag actually changes.
    private func applySimdAggregationDefine() {
        let want = configuration.enableSimdAggregation
        guard simdAggregationCompiled != want else { return }
        simdAggregationCompiled = want
        let defines: [ShaderDefine] = want
            ? [ShaderDefine(key: "PR_SIMD_AGGREGATION", value: NSString(string: "1"))]
            : []
        depthProcessor.defines = defines
        colorProcessor.defines = defines
    }

    /// Encode the compute pipeline into `commandBuffer` for the view applied by
    /// the most recent ``update(renderContext:camera:viewport:index:)``. The
    /// manual counterpart of ``encode(in:)``, which calls it.
    ///
    /// - Throws: Satin's compute uniform-binding failure (`GPUError`); every
    ///   encoder this opened is ended before the error propagates.
    public func encode(_ commandBuffer: MTLCommandBuffer) throws {
        // Ahead of the guards below: an un-updated rasteriser fails *at* them
        // (zero viewport, no resources), which is precisely the silent case.
        reportMissingUpdateIfNeeded()
        guard visible,
              let pixelBuffer,
              outputTexture != nil,
              Int(viewport.z) > 0,
              Int(viewport.w) > 0
        else { return }

        let allClouds = visiblePointClouds.filter { $0.batchCount > 0 }
        // Nearest mode is single-cloud (winner index alone can't identify a
        // cloud); it operates on the first visible cloud.
        let clouds = configuration.renderMode == .nearestPoint ? Array(allClouds.prefix(1)) : allClouds

        // Warn once per cloud if a completed sweep overflowed its LOD capacity
        // (reads last frame's drained stats — cheap, no GPU stall). The cloud
        // os_logs it; route the same message through the diagnostics channel so
        // it is visible in-process too.
        for cloud in allClouds {
            if let warning = cloud.logOverflowWarningIfNeeded() {
                reportDiagnostic(.warning, pass: cloud.label, warning)
            }
        }

        // Front end (both modes): reset stats → LODSelect → finalize dispatch args.
        try encodeLODCompaction(commandBuffer, clouds: clouds)

        // Mode-specific rasterization + reject/resolve into the A textures.
        switch configuration.renderMode {
        case .highQualityAverage:
            try encodeHighQualityAverage(commandBuffer, pixelBuffer: pixelBuffer, clouds: clouds)
        case .nearestPoint:
            try encodeNearestPoint(commandBuffer, cloud: clouds.first)
        }

        // Hole fill (both modes); publish the result as the output/depth textures.
        let (color, depth) = try encodeHoleFill(commandBuffer)
        outputTexture = color
        depthTexture = depth

        // Snapshot this frame's displacement into each cloud's per-camera prev
        // buffer so next frame's color pass can build displacement velocity.
        if configuration.motionBlur > 0 {
            snapshotDisplacementForMotionBlur(commandBuffer, clouds: clouds)
        }

        // Close the timed frame: snapshot this command buffer's reservations and
        // resolve them on completion. No-op while timing is off.
        timingRecorder.finish(commandBuffer)
    }

    /// The pass timer, for the sketch passes (``DisplacementPass`` /
    /// ``TintPass``), which encode into the same command buffer through their
    /// own path and would otherwise be missing from the timing table.
    var passTimingRecorder: PassTimingRecorder { timingRecorder }

    /// Blit each cloud's `displacementBuffer` into its per-camera prev buffer
    /// (lazily allocated), for next frame's motion-blur velocity.
    private func snapshotDisplacementForMotionBlur(_ commandBuffer: MTLCommandBuffer, clouds: [PointRasteriserPointCloud]) {
        guard let key = currentCameraKey,
              let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).MotionBlurDisplacementSnapshot")
        else { return }
        for cloud in clouds {
            guard let src = cloud.displacementBuffer else { continue }
            if cloud.prevDisplacementBuffers[key]?.length != src.length {
                cloud.prevDisplacementBuffers[key] = cloud.makeDisplacementBuffer(storage: .private, label: "\(cloud.label).PrevDisplacement")
            }
            guard let dst = cloud.prevDisplacementBuffers[key] else { continue }
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
        }
        blit.endEncoding()
    }

    /// Advance each cloud's LOD sweep by one frame: reset the back stats at a
    /// sweep start, compact this frame's batch chunk into the back set, finalize
    /// + swap on completion. The raster passes downstream read the **front**
    /// set, so a partial sweep is never rasterized: on non-completing frames the
    /// front (last completed sweep) is untouched; on the completing frame the
    /// swap happens here (CPU-side, between the finalize and raster encoders) so
    /// the raster reads the freshly finalized back set, ordered by the encoder
    /// boundary. See ``PointRasteriserPointCloud`` for the sweep lifecycle.
    private func encodeLODCompaction(_ commandBuffer: MTLCommandBuffer, clouds allClouds: [PointRasteriserPointCloud]) throws {
        // Direct clouds have no LOD set: they are culled per batch every frame
        // (cheap) and never take part in the sweep or its skip.
        let directClouds = allClouds.filter(\.rasterisesDirectly)
        let clouds = directClouds.isEmpty ? allClouds : allClouds.filter { !$0.rasterisesDirectly }
        // The direct passes read the source buffers when this command buffer runs.
        for cloud in directClouds { cloud.willBeRead(by: commandBuffer) }
        let budget = configuration.lodPointsPerFrame
        let fullSweep = budget == 0
        if budget > 0 {
            for cloud in clouds { cloud.ensureDoubleBuffered() }
        }

        // Full-sweep skip: reuse a cloud's front LOD set when nothing
        // selection-affecting changed since its last completed select (exact
        // key match + it already has front data). Amortized mode always runs
        // (it has its own per-frame cadence). Skipped clouds are excluded from
        // every LOD encoder and not advanced, so their front stays intact for
        // the raster passes.
        let cameraKey = currentCameraKey ?? ObjectIdentifier(self)
        var selectClouds: [PointRasteriserPointCloud] = []
        var skipped = 0
        if fullSweep {
            selectClouds.reserveCapacity(clouds.count)
            for cloud in clouds {
                let mapKey = SelectMapKey(cloud: ObjectIdentifier(cloud), camera: cameraKey)
                if cloud.hasFrontData, lastLODSelectKeys[mapKey] == lodSelectKey(for: cloud) {
                    skipped += 1
                } else {
                    selectClouds.append(cloud)
                }
            }
        } else {
            selectClouds = clouds
        }
        lodSelectSkippedLastFrame = skipped
        lodSelectRanLastFrame = selectClouds.count
        guard !selectClouds.isEmpty || !directClouds.isEmpty else { return }

        // Plan each running cloud's chunk once; drive every encoder + the swap.
        let chunks = selectClouds.map { $0.planLODChunk(pointBudget: budget) }

        // Reset back stats only at a sweep start (append accumulates otherwise).
        if let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).LODReset") {
            for (cloud, chunk) in zip(selectClouds, chunks) where chunk.startsSweep {
                guard let stats = cloud.backLodStatsBuffer else { continue }
                blit.fill(buffer: stats, range: 0 ..< stats.length, value: 0)
            }
            for cloud in directClouds {
                guard let stats = cloud.directStatsBuffer else { continue }
                blit.fill(buffer: stats, range: 0 ..< stats.length, value: 0)
            }
            blit.endEncoding()
        }

        // LODSelect this frame's batch chunk into the back set.
        if let encoder = timingRecorder.makeComputeEncoder(commandBuffer, label: "\(label).LODSelect", dispatchType: .concurrent) {
            defer { encoder.endEncoding() }
            lodSelectProcessor.update()
            for (cloud, chunk) in zip(selectClouds, chunks) where chunk.batchCount > 0 {
                cloud.willBeRead(by: commandBuffer)
                bindLODSelect(cloud, chunk: chunk)
                try lodSelectProcessor.encode(into: encoder, isReady: lodSelectProcessor.isEncodeReady)
            }
            if !directClouds.isEmpty {
                directCullProcessor.update()
                for cloud in directClouds {
                    directCullProcessor.batchCount = cloud.batchCount
                    directCullProcessor.batchesBuffer = cloud.batchesBuffer
                    directCullProcessor.filesBuffer = cloud.filesBuffer
                    directCullProcessor.filesBufferOffset = cloud.filesBufferOffset
                    directCullProcessor.visibleBatchesBuffer = cloud.directVisibleBatchesBuffer
                    directCullProcessor.statsBuffer = cloud.directStatsBuffer
                    try directCullProcessor.encode(into: encoder, isReady: directCullProcessor.isEncodeReady)
                }
            }
        }

        // Finalize (clamp count + dispatch args) only for sweeps completing now.
        if let encoder = timingRecorder.makeComputeEncoder(commandBuffer, label: "\(label).LODFinalize", dispatchType: .concurrent) {
            defer { encoder.endEncoding() }
            lodFinalizeProcessor.update()
            for (cloud, chunk) in zip(selectClouds, chunks) where chunk.completesSweep {
                lodFinalizeProcessor.lodStatsBuffer = cloud.backLodStatsBuffer
                lodFinalizeProcessor.dispatchArgsBuffer = cloud.backLodDispatchArgsBuffer
                lodFinalizeProcessor.lodCapacity = UInt32(cloud.lodCapacity)
                lodFinalizeProcessor.itemsPerGroup = UInt32(pointRasteriserThreadsPerGroup)
                try lodFinalizeProcessor.encode(into: encoder, isReady: lodFinalizeProcessor.isEncodeReady)
            }
            // Direct clouds: one threadgroup per visible batch.
            for cloud in directClouds {
                lodFinalizeProcessor.lodStatsBuffer = cloud.directStatsBuffer
                lodFinalizeProcessor.dispatchArgsBuffer = cloud.directDispatchArgsBuffer
                lodFinalizeProcessor.lodCapacity = UInt32(cloud.batchCount)
                lodFinalizeProcessor.itemsPerGroup = 1
                try lodFinalizeProcessor.encode(into: encoder, isReady: lodFinalizeProcessor.isEncodeReady)
            }
        }

        // Advance cursors + swap completed sweeps to front. Must happen after the
        // finalize encoder is recorded and before the raster passes bind `front`.
        for (cloud, chunk) in zip(selectClouds, chunks) {
            cloud.advanceSweep(after: chunk)
        }

        // Remember each full-sweep cloud's completed-select key so a subsequent
        // unchanged frame skips. (Amortized mode leaves the map alone.)
        if fullSweep {
            for cloud in selectClouds {
                lastLODSelectKeys[SelectMapKey(cloud: ObjectIdentifier(cloud), camera: cameraKey)] = lodSelectKey(for: cloud)
            }
        }
    }

    private func encodeHighQualityAverage(_ commandBuffer: MTLCommandBuffer, pixelBuffer: MTLBuffer, clouds: [PointRasteriserPointCloud]) throws {
        clearProcessor.pixelBuffer = pixelBuffer
        clearProcessor.pixelCount = scaledPixelSize.width * scaledPixelSize.height
        try clearProcessor.update(commandBuffer)

        if let encoder = timingRecorder.makeComputeEncoder(commandBuffer, label: "\(label).Depth", dispatchType: .concurrent) {
            defer { encoder.endEncoding() }
            depthProcessor.update()
            let anyDirect = clouds.contains(where: \.rasterisesDirectly)
            if anyDirect { directDepthProcessor.update() }
            for cloud in clouds {
                if cloud.rasterisesDirectly {
                    bindDirectDepth(cloud, pixelBuffer: pixelBuffer)
                    try directDepthProcessor.encode(into: encoder, isReady: directDepthProcessor.isEncodeReady)
                } else {
                    bindDepth(cloud, pixelBuffer: pixelBuffer)
                    try depthProcessor.encode(into: encoder, isReady: depthProcessor.isEncodeReady)
                }
            }
        }

        if let encoder = timingRecorder.makeComputeEncoder(commandBuffer, label: "\(label).Color", dispatchType: .concurrent) {
            defer { encoder.endEncoding() }
            colorProcessor.update()
            let anyDirect = clouds.contains(where: \.rasterisesDirectly)
            if anyDirect { directColorProcessor.update() }
            for cloud in clouds {
                if cloud.rasterisesDirectly {
                    bindDirectColor(cloud, pixelBuffer: pixelBuffer)
                    try directColorProcessor.encode(into: encoder, isReady: directColorProcessor.isEncodeReady)
                } else {
                    bindColor(cloud, pixelBuffer: pixelBuffer)
                    try colorProcessor.encode(into: encoder, isReady: colorProcessor.isEncodeReady)
                }
            }
        }

        resolveProcessor.pixelBuffer = pixelBuffer
        resolveProcessor.outputTexture = resolveColorTexture
        resolveProcessor.depthTexture = resolveDepthTexture
        try resolveProcessor.update(commandBuffer)
    }

    /// Nearest-point rasterization (single cloud): the Apple9 64-bit fast path
    /// or the portable two-pass fallback, both converging on the shared uint
    /// depth/index buffers, then the nearest reject+resolve.
    private func encodeNearestPoint(_ commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud?) throws {
        guard let cloud, try encodeNearestWinner(commandBuffer, cloud: cloud),
              let depths = nearestDepthBuffer,
              let indices = nearestIndexBuffer
        else { return }

        nearestResolveProcessor.depthsBuffer = depths
        nearestResolveProcessor.indicesBuffer = indices
        // A direct cloud's winners are source indices, so its source colours.
        nearestResolveProcessor.lodColorsBuffer = cloud.rasterisesDirectly ? cloud.colorsBuffer : cloud.frontLodColorsBuffer
        nearestResolveProcessor.outputTexture = resolveColorTexture
        nearestResolveProcessor.depthTexture = resolveDepthTexture
        try nearestResolveProcessor.update(commandBuffer)
    }

    /// Fill `nearestDepthBuffer` + `nearestIndexBuffer` for `cloud` from its front
    /// LOD set: per pixel the nearest LOD point's depth + winning **LOD index**
    /// (0xffffffff where no point lands). The Apple9 64-bit winner + split, or the
    /// portable two-pass fallback. No resolve — shared by nearest render + pick.
    @discardableResult
    private func encodeNearestWinner(_ commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud) throws -> Bool {
        if cloud.rasterisesDirectly { return try encodeDirectNearestWinner(commandBuffer, cloud: cloud) }
        guard let depths = nearestDepthBuffer,
              let indices = nearestIndexBuffer,
              let lodPositions = cloud.frontLodPositionsBuffer,
              let files = cloud.filesBuffer,
              let stats = cloud.frontLodStatsBuffer,
              let args = cloud.frontLodDispatchArgsBuffer
        else { return false }

        let pixelCount = scaledPixelSize.width * scaledPixelSize.height

        if capabilities.use64BitAtomics, let winner = nearestWinnerBuffer {
            if let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).NearestReset") {
                blit.fill(buffer: winner, range: 0 ..< winner.length, value: 0)
                blit.endEncoding()
            }
            nearestWinner64Processor.lodPositionsBuffer = lodPositions
            nearestWinner64Processor.filesBuffer = files
            nearestWinner64Processor.filesBufferOffset = cloud.filesBufferOffset
            nearestWinner64Processor.winnerBuffer = winner
            nearestWinner64Processor.lodStatsBuffer = stats
            nearestWinner64Processor.indirectArgsBuffer = args
            try nearestWinner64Processor.update(commandBuffer)

            nearestSplitProcessor.pixelCount = pixelCount
            nearestSplitProcessor.winnerBuffer = winner
            nearestSplitProcessor.depthsBuffer = depths
            nearestSplitProcessor.indicesBuffer = indices
            try nearestSplitProcessor.update(commandBuffer)
        } else {
            if let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).NearestReset") {
                blit.fill(buffer: depths, range: 0 ..< depths.length, value: 0)
                blit.fill(buffer: indices, range: 0 ..< indices.length, value: 0xff)
                blit.endEncoding()
            }
            nearestDepthProcessor.lodPositionsBuffer = lodPositions
            nearestDepthProcessor.filesBuffer = files
            nearestDepthProcessor.filesBufferOffset = cloud.filesBufferOffset
            nearestDepthProcessor.depthsBuffer = depths
            nearestDepthProcessor.lodStatsBuffer = stats
            nearestDepthProcessor.indirectArgsBuffer = args
            try nearestDepthProcessor.update(commandBuffer)

            nearestIndexProcessor.lodPositionsBuffer = lodPositions
            nearestIndexProcessor.filesBuffer = files
            nearestIndexProcessor.filesBufferOffset = cloud.filesBufferOffset
            nearestIndexProcessor.depthsBuffer = depths
            nearestIndexProcessor.indicesBuffer = indices
            nearestIndexProcessor.lodStatsBuffer = stats
            nearestIndexProcessor.indirectArgsBuffer = args
            try nearestIndexProcessor.update(commandBuffer)
        }
        return true
    }

    /// ``encodeNearestWinner(_:cloud:)`` for a direct cloud: the same two routes,
    /// over the visible-batch list, with pack-order source indices as winners.
    private func encodeDirectNearestWinner(_ commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud) throws -> Bool {
        guard let depths = nearestDepthBuffer,
              let indices = nearestIndexBuffer,
              cloud.directVisibleBatchesBuffer != nil,
              cloud.directStatsBuffer != nil
        else { return false }
        for processor in directNearestRasterProcessors {
            processor.visibleBatchesBuffer = cloud.directVisibleBatchesBuffer
            processor.filesBuffer = cloud.filesBuffer
            processor.filesBufferOffset = cloud.filesBufferOffset
            processor.statsBuffer = cloud.directStatsBuffer
            processor.batchesBuffer = cloud.batchesBuffer
            processor.xyzLowBuffer = cloud.xyzLowBuffer
            processor.xyzMedBuffer = cloud.xyzMedBuffer
            processor.xyzHighBuffer = cloud.xyzHighBuffer
            processor.levelsBuffer = cloud.levelsBuffer
            processor.indirectArgsBuffer = cloud.directDispatchArgsBuffer
            processor.directBatchCount = capabilities.useIndirectDispatch ? 0 : cloud.batchCount
        }

        if capabilities.use64BitAtomics, let winner = nearestWinnerBuffer {
            if let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).NearestReset") {
                blit.fill(buffer: winner, range: 0 ..< winner.length, value: 0)
                blit.endEncoding()
            }
            directNearestWinner64Processor.winnerBuffer = winner
            try directNearestWinner64Processor.update(commandBuffer)

            nearestSplitProcessor.pixelCount = scaledPixelSize.width * scaledPixelSize.height
            nearestSplitProcessor.winnerBuffer = winner
            nearestSplitProcessor.depthsBuffer = depths
            nearestSplitProcessor.indicesBuffer = indices
            try nearestSplitProcessor.update(commandBuffer)
        } else {
            if let blit = timingRecorder.makeBlitEncoder(commandBuffer, label: "\(label).NearestReset") {
                blit.fill(buffer: depths, range: 0 ..< depths.length, value: 0)
                blit.fill(buffer: indices, range: 0 ..< indices.length, value: 0xff)
                blit.endEncoding()
            }
            directNearestDepthProcessor.depthsBuffer = depths
            try directNearestDepthProcessor.update(commandBuffer)
            directNearestIndexProcessor.depthsBuffer = depths
            directNearestIndexProcessor.indicesBuffer = indices
            try directNearestIndexProcessor.update(commandBuffer)
        }
        return true
    }

    /// Cull a direct cloud for the view currently pushed to
    /// ``directCullProcessor``, on encoders of its own. The frame path folds
    /// this into the LOD encoders; a pick has no frame around it.
    private func encodeDirectCull(_ commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud) throws {
        guard let stats = cloud.directStatsBuffer else { return }
        cloud.willBeRead(by: commandBuffer)
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.fill(buffer: stats, range: 0 ..< stats.length, value: 0)
            blit.endEncoding()
        }
        directCullProcessor.batchCount = cloud.batchCount
        directCullProcessor.batchesBuffer = cloud.batchesBuffer
        directCullProcessor.filesBuffer = cloud.filesBuffer
        directCullProcessor.filesBufferOffset = cloud.filesBufferOffset
        directCullProcessor.visibleBatchesBuffer = cloud.directVisibleBatchesBuffer
        directCullProcessor.statsBuffer = stats
        try directCullProcessor.update(commandBuffer)

        lodFinalizeProcessor.lodStatsBuffer = stats
        lodFinalizeProcessor.dispatchArgsBuffer = cloud.directDispatchArgsBuffer
        lodFinalizeProcessor.lodCapacity = UInt32(cloud.batchCount)
        lodFinalizeProcessor.itemsPerGroup = 1
        try lodFinalizeProcessor.update(commandBuffer)
    }

    // MARK: - Picking

    /// Pick the front-most point of `cloud` under a viewport location, returning
    /// the **pack-order** source index — the same index the ``DisplacementPass`` /
    /// ``TintPass`` buffers use, and into a ``PackedPointCloud``'s
    /// `orderedPositions` / `sourceIndices`.
    ///
    /// Runs the nearest-winner pass for `cloud` off-screen on its own command
    /// buffer, **waits**, reads back the winning LOD index in a small band around
    /// the cursor, and maps it through the cloud's `lodSourceIndices`. Nearest
    /// mode uses undisplaced LOD positions (mirrors the sibling), so picking
    /// ignores displacement. Call between frames (e.g. from a click handler), not
    /// inside the render loop — it shares the rasteriser's nearest buffers.
    ///
    /// - Parameters:
    ///   - ndc: pick location in normalized device coords, x/y in `[-1, 1]` with
    ///     **y up**.
    ///   - cloud: the point cloud to test (one of ``pointClouds``).
    ///   - camera: the camera the cloud is rendered through.
    ///   - searchRadius: pixel radius of the band searched around the cursor
    ///     (point clouds are sparse; the exact pixel is often empty).
    /// - Returns: the pack-order source index under `ndc`, or `nil` if off-cloud.
    /// - Throws: the nearest pass's Satin uniform-binding failure (`GPUError`).
    public func pickPointIndex(atNDC ndc: SIMD2<Float>, in cloud: PointRasteriserPointCloud, camera: Camera, searchRadius: Int = 10) throws -> UInt32? {
        // The nearest-index buffer is at the supersampled resolution, so map and
        // index in that space (NDC is resolution-independent).
        let (width, height) = scaledPixelSize
        guard width > 0, height > 0, nearestIndexBuffer != nil, cloud.frontLodPositionsBuffer != nil else { return nil }
        let s = max(1.0, renderScale)

        // NDC (y-up) → buffer pixel (the winner pass flips Y).
        let px = min(max(Int((ndc.x * 0.5 + 0.5) * Float(width)), 0), width - 1)
        let pyFromBottom = Int((ndc.y * 0.5 + 0.5) * Float(height))
        let py = min(max(height - 1 - pyFromBottom, 0), height - 1)

        // Configure the nearest processors for this camera (subset of update()),
        // through the same point-size derivation so a pick can't disagree with
        // what was rendered.
        let screenSize = SIMD2<UInt32>(UInt32(width), UInt32(height))
        let pointSize = pointSizeUniforms
        for processor in nearestRasterProcessors {
            processor.screenSize = screenSize
            processor.viewMatrix = camera.viewMatrix
            processor.projectionMatrix = camera.projectionMatrix
            processor.pointSizeMode = pointSize.mode
            processor.minimumPointSize = pointSize.minimum
            processor.maximumPointSize = pointSize.maximum
            processor.pointSizeScale = pointSize.scale
        }
        cloud.updateFiles(viewProjection: camera.projectionMatrix * camera.viewMatrix, modelMatrix: cloud.worldMatrix)
        if cloud.rasterisesDirectly {
            for processor in directNearestRasterProcessors {
                copyProjectionUniforms(from: nearestWinner64Processor, to: processor)
                processor.lodDither = configuration.enableLODDither
            }
            directCullProcessor.screenSize = screenSize
            directCullProcessor.viewMatrix = camera.viewMatrix
            directCullProcessor.projectionMatrix = camera.projectionMatrix
            directCullProcessor.enableFrustumCulling = configuration.enableFrustumCulling
            directCullProcessor.lodBias = configuration.lodBias
            directCullProcessor.enableCLOD = configuration.enableCLOD
        }

        let stride = MemoryLayout<UInt32>.stride
        // Search radius is a screen-pixel budget; widen it into the supersampled
        // buffer so the picked region matches on-screen regardless of renderScale.
        let r = Int((Float(max(0, searchRadius)) * s).rounded())
        let rowStart = max(0, py - r), rowEnd = min(height - 1, py + r)
        let rowCount = rowEnd - rowStart + 1
        let bandLength = rowCount * width * stride

        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else { return nil }
        commandBuffer.label = "\(label).Pick"
        // A direct cloud is culled for the pick camera here; an LOD-set cloud
        // is picked from the selection of its last rendered frame.
        if cloud.rasterisesDirectly { try encodeDirectCull(commandBuffer, cloud: cloud) }
        guard try encodeNearestWinner(commandBuffer, cloud: cloud),
              let indices = nearestIndexBuffer,
              let staging = context.device.makeBuffer(length: bandLength, options: .storageModeShared),
              let blit = commandBuffer.makeBlitCommandEncoder()
        else { return nil }
        blit.label = "\(label).PickReadback"
        blit.copy(from: indices, sourceOffset: rowStart * width * stride, to: staging, destinationOffset: 0, size: bandLength)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        // Nearest non-sentinel LOD index to the cursor within the circular window.
        let buf = staging.contents().bindMemory(to: UInt32.self, capacity: rowCount * width)
        var bestLodIndex: UInt32?
        var bestDist = Int.max
        let r2 = r * r
        for y in rowStart ... rowEnd {
            let dy = y - py
            let rowBase = (y - rowStart) * width
            for x in max(0, px - r) ... min(width - 1, px + r) {
                let dx = x - px
                let dist = dx * dx + dy * dy
                if dist > r2 || dist >= bestDist { continue }
                let v = buf[rowBase + x]
                if v != UInt32.max { bestDist = dist; bestLodIndex = v }
            }
        }
        guard let lodIndex = bestLodIndex else { return nil }
        // A direct cloud's winner already is the pack-order source index.
        return cloud.rasterisesDirectly ? lodIndex : cloud.frontLODSourceIndex(at: Int(lodIndex))
    }

    /// Run `holeFillIterations` neighbor-average passes, ping-ponging color and
    /// depth between the A/B textures. Returns the textures holding the final
    /// result (the A textures unchanged when hole fill is disabled).
    private func encodeHoleFill(_ commandBuffer: MTLCommandBuffer) throws -> (MTLTexture?, MTLTexture?) {
        let iterations = max(0, configuration.holeFillIterations)
        guard iterations > 0,
              let colorA = resolveColorTexture, let colorB = resolveColorTextureB,
              let depthA = resolveDepthTexture, let depthB = resolveDepthTextureB
        else {
            return (resolveColorTexture, resolveDepthTexture)
        }

        holeFillProcessor.width = scaledPixelSize.width
        holeFillProcessor.height = scaledPixelSize.height

        var srcColor = colorA, dstColor = colorB
        var srcDepth = depthA, dstDepth = depthB
        for _ in 0 ..< iterations {
            holeFillProcessor.inputColorTexture = srcColor
            holeFillProcessor.inputDepthTexture = srcDepth
            holeFillProcessor.outputColorTexture = dstColor
            holeFillProcessor.outputDepthTexture = dstDepth
            try holeFillProcessor.update(commandBuffer)
            swap(&srcColor, &dstColor)
            swap(&srcDepth, &dstDepth)
        }
        // After the final swap, src holds the most recent output.
        return (srcColor, srcDepth)
    }

    /// Composite the resolved cloud over the render pass. Depth-aware when
    /// ``PointRasteriserConfiguration/writesSceneDepth`` is set, a depth
    /// texture exists and the pass has a depth attachment; else an
    /// always-on-top overlay.
    ///
    /// Loads the pass's existing colour and depth (see
    /// ``compositeDescriptor(_:)``). Throws whatever Satin's post-process draw
    /// throws (`SubmissionError`, GPU allocation failures).
    public func draw(renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        guard let outputTexture else { return }
        let descriptor = compositeDescriptor(renderPassDescriptor)
        if usesDepthComposite(descriptor), let depthTexture {
            postDepthMaterial.set(outputTexture, index: FragmentTextureIndex.Custom1)
            postDepthMaterial.set(depthTexture, index: FragmentTextureIndex.Custom2)
            try postDepthProcessor.draw(frame: lastFrame, renderPassDescriptor: descriptor, commandBuffer: commandBuffer)
        } else {
            postMaterial.set(outputTexture, index: FragmentTextureIndex.Custom1)
            try postProcessor.draw(frame: lastFrame, renderPassDescriptor: descriptor, commandBuffer: commandBuffer)
        }
    }

    /// Composite onto a specific sub-region of the render target — e.g. one eye's
    /// half viewport for stereo offline rendering, or a sub-rect for a
    /// reference-plane / offline export. Forwards to Satin's
    /// `PostProcessEncoder.draw(viewports:)`, which honors the supplied viewport
    /// instead of the post-processor's internal renderer viewport. Same
    /// depth-aware vs. always-on-top branching as ``draw(renderPassDescriptor:commandBuffer:)``.
    public func draw(
        renderPassDescriptor: MTLRenderPassDescriptor,
        commandBuffer: MTLCommandBuffer,
        viewport: MTLViewport
    ) throws {
        guard let outputTexture else { return }
        let descriptor = compositeDescriptor(renderPassDescriptor)
        if usesDepthComposite(descriptor), let depthTexture {
            postDepthMaterial.set(outputTexture, index: FragmentTextureIndex.Custom1)
            postDepthMaterial.set(depthTexture, index: FragmentTextureIndex.Custom2)
            try postDepthProcessor.draw(
                frame: lastFrame,
                renderPassDescriptor: descriptor,
                commandBuffer: commandBuffer,
                viewports: [viewport]
            )
        } else {
            postMaterial.set(outputTexture, index: FragmentTextureIndex.Custom1)
            try postProcessor.draw(
                frame: lastFrame,
                renderPassDescriptor: descriptor,
                commandBuffer: commandBuffer,
                viewports: [viewport]
            )
        }
    }

    /// Whether to take the depth-aware composite: asked for by the configuration
    /// **and** the pass has a depth attachment to test and write against.
    ///
    /// Satin 20.0.0-Beta-1's post-process encoder drew through a full
    /// `RenderEncoder`, which supplied a depth texture of its own when the pass
    /// had none; the current one draws into the descriptor as given, so a depth
    /// pipeline in a pass without depth draws nothing. Without a depth
    /// attachment there is no scene depth to occlude against anyway, so the
    /// always-on-top overlay is the same picture.
    private func usesDepthComposite(_ descriptor: MTLRenderPassDescriptor) -> Bool {
        configuration.writesSceneDepth && descriptor.depthAttachment?.texture != nil
    }

    /// A copy of the caller's descriptor with the depth/stencil actions the
    /// composite used under Satin 20.0.0-Beta-1, whose `PostProcessEncoder`
    /// took `depthLoadAction: .load` (store `.store`; stencil clear /
    /// don't-care). Satin's post-process encoder now applies only the colour
    /// actions and otherwise draws with the descriptor's own depth actions —
    /// typically `.clear` on a view's descriptor, which would wipe the scene
    /// depth the depth-aware composite tests against. The caller's descriptor
    /// is left untouched, as before.
    private func compositeDescriptor(_ renderPassDescriptor: MTLRenderPassDescriptor) -> MTLRenderPassDescriptor {
        // swiftlint:disable:next force_cast
        let descriptor = renderPassDescriptor.copy() as! MTLRenderPassDescriptor
        if let depth = descriptor.depthAttachment, depth.texture != nil {
            depth.loadAction = .load
            depth.storeAction = depth.resolveTexture != nil ? .storeAndMultisampleResolve : .store
        }
        if let stencil = descriptor.stencilAttachment, stencil.texture != nil {
            stencil.loadAction = .clear
            stencil.storeAction = stencil.resolveTexture != nil ? .multisampleResolve : .dontCare
        }
        return descriptor
    }

    // MARK: - Bindings

    // LODSelect appends into the BACK set (the in-flight sweep).
    private func bindLODSelect(_ cloud: PointRasteriserPointCloud, chunk: PointRasteriserPointCloud.LODChunk) {
        lodSelectProcessor.batchCount = chunk.batchCount
        lodSelectProcessor.firstBatch = UInt32(chunk.firstBatch)
        lodSelectProcessor.lodCapacity = UInt32(cloud.lodCapacity)
        lodSelectProcessor.batchesBuffer = cloud.batchesBuffer
        lodSelectProcessor.xyzLowBuffer = cloud.xyzLowBuffer
        lodSelectProcessor.xyzMedBuffer = cloud.xyzMedBuffer
        lodSelectProcessor.xyzHighBuffer = cloud.xyzHighBuffer
        lodSelectProcessor.filesBuffer = cloud.filesBuffer
        lodSelectProcessor.filesBufferOffset = cloud.filesBufferOffset
        lodSelectProcessor.colorsBuffer = cloud.colorsBuffer
        lodSelectProcessor.levelsBuffer = cloud.levelsBuffer
        lodSelectProcessor.lodPositionsBuffer = cloud.backLodPositionsBuffer
        lodSelectProcessor.lodColorsBuffer = cloud.backLodColorsBuffer
        lodSelectProcessor.lodSourceIndicesBuffer = cloud.backLodSourceIndicesBuffer
        lodSelectProcessor.lodStatsBuffer = cloud.backLodStatsBuffer
    }

    // Raster passes read the FRONT set (the last completed sweep). Displacement /
    // tint / prev-displacement bind to the cloud's own buffers or a shared
    // stand-in (see ``standIn(readable:forPoints:)``): the shaders gate reads on
    // the feature flags, so with a flag off a tiny never-read dummy satisfies
    // Metal's "argument bound" requirement, and with a flag on but no real buffer
    // a full-size zeroed buffer reads as zeros = no effect.
    private func bindDepth(_ cloud: PointRasteriserPointCloud, pixelBuffer: MTLBuffer) {
        depthProcessor.lodPositionsBuffer = cloud.frontLodPositionsBuffer
        depthProcessor.filesBuffer = cloud.filesBuffer
        depthProcessor.filesBufferOffset = cloud.filesBufferOffset
        depthProcessor.pixelBuffer = pixelBuffer
        depthProcessor.lodStatsBuffer = cloud.frontLodStatsBuffer
        depthProcessor.lodSourceIndicesBuffer = cloud.frontLodSourceIndicesBuffer
        depthProcessor.displacementBuffer = cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        depthProcessor.tintBuffer = cloud.tintBuffer
            ?? standIn(readable: isTintActive, forPoints: cloud.totalPoints)
        depthProcessor.indirectArgsBuffer = cloud.frontLodDispatchArgsBuffer
        depthProcessor.lodCapacity = capabilities.useIndirectDispatch ? 0 : cloud.lodCapacity
    }

    private func bindColor(_ cloud: PointRasteriserPointCloud, pixelBuffer: MTLBuffer) {
        colorProcessor.lodPositionsBuffer = cloud.frontLodPositionsBuffer
        colorProcessor.lodColorsBuffer = cloud.frontLodColorsBuffer
        colorProcessor.filesBuffer = cloud.filesBuffer
        colorProcessor.filesBufferOffset = cloud.filesBufferOffset
        colorProcessor.pixelBuffer = pixelBuffer
        colorProcessor.lodStatsBuffer = cloud.frontLodStatsBuffer
        colorProcessor.lodSourceIndicesBuffer = cloud.frontLodSourceIndicesBuffer
        colorProcessor.displacementBuffer = cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        colorProcessor.tintBuffer = cloud.tintBuffer
            ?? standIn(readable: isTintActive, forPoints: cloud.totalPoints)
        // Previous-frame displacement, keyed per eye (nil → stand in the current
        // one, i.e. zero displacement velocity this frame). Only read when
        // displacement is on (the shader gates it behind `applyDisplacement`).
        let prev = currentCameraKey.flatMap { cloud.prevDisplacementBuffers[$0] }
            ?? cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        colorProcessor.prevDisplacementBuffer = prev
        colorProcessor.indirectArgsBuffer = cloud.frontLodDispatchArgsBuffer
        colorProcessor.lodCapacity = capabilities.useIndirectDispatch ? 0 : cloud.lodCapacity
    }

    private func bindDirectDepth(_ cloud: PointRasteriserPointCloud, pixelBuffer: MTLBuffer) {
        let p = directDepthProcessor
        p.visibleBatchesBuffer = cloud.directVisibleBatchesBuffer
        p.batchesBuffer = cloud.batchesBuffer
        p.xyzLowBuffer = cloud.xyzLowBuffer
        p.xyzMedBuffer = cloud.xyzMedBuffer
        p.xyzHighBuffer = cloud.xyzHighBuffer
        p.levelsBuffer = cloud.levelsBuffer
        p.filesBuffer = cloud.filesBuffer
        p.filesBufferOffset = cloud.filesBufferOffset
        p.pixelBuffer = pixelBuffer
        p.lodStatsBuffer = cloud.directStatsBuffer
        p.displacementBuffer = cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        p.tintBuffer = cloud.tintBuffer
            ?? standIn(readable: isTintActive, forPoints: cloud.totalPoints)
        p.indirectArgsBuffer = cloud.directDispatchArgsBuffer
        p.directBatchCount = capabilities.useIndirectDispatch ? 0 : cloud.batchCount
    }

    private func bindDirectColor(_ cloud: PointRasteriserPointCloud, pixelBuffer: MTLBuffer) {
        let p = directColorProcessor
        p.visibleBatchesBuffer = cloud.directVisibleBatchesBuffer
        p.batchesBuffer = cloud.batchesBuffer
        p.xyzLowBuffer = cloud.xyzLowBuffer
        p.xyzMedBuffer = cloud.xyzMedBuffer
        p.xyzHighBuffer = cloud.xyzHighBuffer
        p.levelsBuffer = cloud.levelsBuffer
        // The inherited colour binding carries the source colours here.
        p.lodColorsBuffer = cloud.colorsBuffer
        p.filesBuffer = cloud.filesBuffer
        p.filesBufferOffset = cloud.filesBufferOffset
        p.pixelBuffer = pixelBuffer
        p.lodStatsBuffer = cloud.directStatsBuffer
        p.displacementBuffer = cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        p.tintBuffer = cloud.tintBuffer
            ?? standIn(readable: isTintActive, forPoints: cloud.totalPoints)
        p.prevDisplacementBuffer = currentCameraKey.flatMap { cloud.prevDisplacementBuffers[$0] }
            ?? cloud.displacementBuffer
            ?? standIn(readable: isDisplacementActive, forPoints: cloud.totalPoints)
        p.indirectArgsBuffer = cloud.directDispatchArgsBuffer
        p.directBatchCount = capabilities.useIndirectDispatch ? 0 : cloud.batchCount
    }

    /// Stand-in for a per-point feature buffer the cloud doesn't provide.
    /// `readable` says whether the corresponding feature flag is on, i.e. whether
    /// the shader will actually dereference it: if so it needs a full-size zero
    /// buffer, otherwise the tiny never-read ``dummyStandIn`` satisfies Metal's
    /// "argument bound" requirement for free.
    private func standIn(readable: Bool, forPoints points: Int) -> MTLBuffer? {
        readable ? zeroStandIn(forPoints: points) : dummyStandIn
    }

    /// A single small buffer bound wherever the shader is guaranteed not to read
    /// it (feature flag off). Allocated once, never grown.
    private var dummyStandInBuffer: MTLBuffer?
    private var dummyStandIn: MTLBuffer? {
        if let buf = dummyStandInBuffer { return buf }
        let length = 4096
        guard let buf = context.device.makeBuffer(length: length, options: .storageModeShared) else { return nil }
        buf.label = "\(label).DummyStandIn"
        memset(buf.contents(), 0, length)
        dummyStandInBuffer = buf
        return buf
    }

    /// A shared zeroed buffer covering `points` (16 B/point — fits float3 and
    /// float4), allocated once and grown as larger clouds appear. Shared storage
    /// so it is zeroed on the CPU (no extra command buffer); read as zeros by the
    /// GPU on Apple's unified memory with no penalty.
    private var zeroStandInBuffer: MTLBuffer?
    private var zeroStandInPoints = 0
    private func zeroStandIn(forPoints points: Int) -> MTLBuffer? {
        if let buf = zeroStandInBuffer, zeroStandInPoints >= points { return buf }
        let stride = MemoryLayout<SIMD4<Float>>.stride
        let length = max(points, 1) * stride
        guard let buf = context.device.makeBuffer(length: length, options: .storageModeShared) else { return zeroStandInBuffer }
        buf.label = "\(label).ZeroStandIn"
        memset(buf.contents(), 0, length)
        zeroStandInBuffer = buf
        zeroStandInPoints = max(points, 1)
        return buf
    }

    // MARK: - Resources

    private func resizeResources() {
        // Internal buffers render at the supersampled resolution…
        let (width, height) = scaledPixelSize
        let pixelCount = width * height
        guard width > 0, height > 0, pixelCount > 0 else { return }

        let key = SIMD2<Int32>(Int32(width), Int32(height))
        let resources = resourceCache[key] ?? allocateAndCache(width: width, height: height, key: key)

        if let idx = resourceCacheLRU.firstIndex(of: key) { resourceCacheLRU.remove(at: idx) }
        resourceCacheLRU.append(key)

        self.resources = resources
        // Default published result is the resolve target; hole fill overrides it
        // per frame in `encode`.
        outputTexture = resources.colorTexture
        depthTexture = resources.depthTexture

        clearProcessor.pixelCount = pixelCount
        resolveProcessor.width = width
        resolveProcessor.height = height
        resolveProcessor.backgroundColor = configuration.backgroundColor
        nearestResolveProcessor.width = width
        nearestResolveProcessor.height = height
        nearestResolveProcessor.backgroundColor = configuration.backgroundColor
        holeFillProcessor.width = width
        holeFillProcessor.height = height
        // …but the composite resolves back down to the drawable viewport (it
        // samples the supersampled `outputTexture` with normalized coords, so
        // the larger source is bilinearly downsampled = supersampling).
        postProcessor.resize(size: (viewport.z, viewport.w), scaleFactor: scaleFactor)
        postDepthProcessor.resize(size: (viewport.z, viewport.w), scaleFactor: scaleFactor)
    }

    private func allocateAndCache(width: Int, height: Int, key: SIMD2<Int32>) -> CachedResources {
        let pixelCount = width * height
        let pixel = context.device.makeBuffer(
            length: pixelCount * MemoryLayout<RasterPixel>.stride,
            options: .storageModePrivate
        )!
        pixel.label = "\(label).Pixels[\(width)x\(height)]"
        let colorA = makeOutputTexture(width: width, height: height, label: "\(label).ColorA[\(width)x\(height)]")!
        let depthA = makeDepthTexture(width: width, height: height, label: "\(label).DepthA[\(width)x\(height)]")!

        // The hole-fill B pair and the nearest-mode scratch buffers stay nil
        // here — they are materialised on first use by the accessors above, so a
        // cache entry only pays for what the current mode actually renders.
        let resources = CachedResources(
            width: width, height: height,
            pixelBuffer: pixel,
            colorTexture: colorA,
            depthTexture: depthA
        )
        resourceCache[key] = resources
        while resourceCacheLRU.count >= Self.resourceCacheCap {
            let evict = resourceCacheLRU.removeFirst()
            resourceCache.removeValue(forKey: evict)
        }
        return resources
    }

    private func makeOutputTexture(width: Int, height: Int, label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite, .renderTarget]
        descriptor.storageMode = .private
        let texture = context.device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }

    private func makeDepthTexture(width: Int, height: Int, label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private
        let texture = context.device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }
}
