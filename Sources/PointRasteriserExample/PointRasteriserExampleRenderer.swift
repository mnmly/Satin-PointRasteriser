#if os(macOS)
import AppKit
import Metal
import Satin
import SatinPointRasteriser
import simd
#if canImport(SwiftPDAL)
import SatinPointRasteriserStreaming
import SwiftPDAL
#endif

/// `ViewRenderer` driving a ``PointRasteriser`` over a fixture cube grid (or a
/// loaded PLY), modeled on Satin-ComputeRasteriser's app renderer. Clears to
/// dark gray, composites the resolved cloud on top, and orbits with a
/// `PerspectiveCameraController`.
///
/// Configuration is **pulled**, not pushed: every frame's `update()` rebuilds
/// a `PointRasteriserConfiguration` from ``appState`` and assigns it to
/// `rasteriser.configuration`, so the settings UI (bound directly to
/// ``appState``) needs no per-field setter plumbing — see
/// ``PointRasteriserExampleState``.
final class PointRasteriserExampleRenderer: ViewRenderer, @unchecked Sendable {
    private lazy var renderer = RenderEncoder(context: defaultContext)
    let rasteriser: PointRasteriser
    private(set) var pointCloud: PointRasteriserPointCloud
    private lazy var scene = Object(context: defaultContext, label: "PointRasteriser Example", [rasteriser])

    private lazy var camera = PerspectiveCamera(
        context: defaultContext,
        position: [0, 0, 2.4],
        near: 0.01,
        far: 100,
        fov: 45
    )
    private var cameraController: PerspectiveCameraController?
    private var currentViewport: SIMD2<Float> = SIMD2(800, 600)
    private var currentScaleFactor: Float = 1

    /// Settings-UI state; mirrored into `rasteriser.configuration` every frame.
    let appState = PointRasteriserExampleState()

    /// Every cloud from the most recent PLY import (one per selected file).
    /// `pointCloud` is the first of these (the telemetry / DoF "front" cloud);
    /// the rest are extra clouds the rasteriser merges each frame.
    private var plyClouds: [PointRasteriserPointCloud] = []

    #if canImport(SwiftPDAL)
    // One StreamingAdapter / cloud per open COPC file. PointRasteriser
    // traverses and merges all added clouds per frame, so concurrent streams
    // "just work" — this exercises the merged multi-cloud dispatch path.
    private var streamingAdapters: [StreamingAdapter] = []
    private var streamingClouds: [PointRasteriserPointCloud] = []
    private var lastCOPCURLs: [URL] = []
    #endif
    /// COPC files to auto-load on `setup()` (from repeatable `--copc <path>`
    /// launch arguments). Loaded through the same path as the file importer.
    private let initialCOPCURLs: [URL]

    // Cycled by the 'A' key: 0 = full sweep (default), then amortized budgets.
    // Mirrors into `appState.lodPointsPerFrame` (the settings UI slider drives
    // the same field), so either input source stays in sync.
    private let amortizeBudgets = [0, 40_000, 8_000]
    private var amortizeIndex = 0

    // 'D' toggles a live-compiled sine-wave displacement sketch (proves the
    // DisplacementPass end-to-end, independent of the DoF recipe below). Both
    // write each cloud's displacementBuffer — don't enable both at once.
    private var displacementPass: DisplacementPass?
    private var displaceTime: Float = 0
    private let startDate = Date()

    /// Demo sketch: warps points vertically by a travelling sine of world-X.
    /// `amplitude` and `frequency` are bound per frame (USER1/USER2) so the
    /// settings sliders can amplify the wave — essential for large COPC scenes
    /// where the old hard-coded 0.08 unit / ×8 values were invisible.
    private static let displacementKernel = """
    kernel void computeDisplacement(
        uint id [[thread_position_in_grid]],
        SCR_DISPLACEMENT_KERNEL_BUFFERS,
        constant float &time [[buffer(SCR_DISP_BUF_USER0)]],
        constant float &amplitude [[buffer(SCR_DISP_BUF_USER1)]],
        constant float &frequency [[buffer(SCR_DISP_BUF_USER2)]]
    ) {
        RasterBatch batch; uint pointIndex; uint localOffset;
        if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
        const float wave = sin(p.x * frequency + time * 3.0) * amplitude;
        displacements[pointIndex] = float3(0.0, wave, 0.0);
    }
    """

    // MARK: - Depth of field (physically-based thin lens: the DisplacementPass
    // draws one stochastic aperture sample per point per frame; the TintPass in
    // coverage/OIT mode makes defocused points translucent instead of
    // hard-occluding; an app-owned accumulation pass averages frames while the
    // image is static so the stochastic scatter converges to true bokeh).

    private var dofDisplacementPass: DisplacementPass?
    private var dofTintPass: TintPass?
    /// Monotonic frame counter seeding the per-point aperture sample, so every
    /// frame draws a fresh sample and accumulation actually converges.
    private var dofFrameIndex: UInt32 = 0

    // Temporal accumulation (app-owned; deliberately raw Metal rather than the
    // library's pass machinery — it operates on the rasteriser's output image,
    // not on points).
    // Post-process scatter-as-gather bokeh (app-owned, raw Metal for the same
    // reason: it works on the resolved image, not on points). Reads private
    // copies of the published colour/depth textures and rewrites `outputTexture`
    // in place, so it must not read and write the same texture.
    private var dofPostBokehPipeline: MTLComputePipelineState?
    /// Tile prepass: per-16×16-tile max CoC, then a dilate so a tile inherits the
    /// CoC of every splat that can reach into it. The main gather uses the
    /// dilated value as its *local* search radius.
    private var dofTileMaxPipeline: MTLComputePipelineState?
    private var dofTileDilatePipeline: MTLComputePipelineState?
    private var dofPostColorCopy: MTLTexture?
    private var dofPostDepthCopy: MTLTexture?
    private var dofTileMaxTexture: MTLTexture?
    private var dofTileDilatedTexture: MTLTexture?

    private var dofAccumulationPipeline: MTLComputePipelineState?
    private var dofSumTexture: MTLTexture?
    private var dofAccumulatedFrames: Int = 0
    private var dofAccumulationKey: DofAccumulationKey?
    /// Stop folding in new samples past this count (keep displaying the average).
    private static let dofMaxAccumulatedFrames = 1024
    // No enabled→disabled edge tracking needed: `disable()` releases the
    // rasteriser's effect slot only if the calling pass still owns it, so
    // disabling an idle DoF pass every frame can no longer switch off the
    // 'D'-key sine demo's displacement.
    /// World-space centre of the loaded cloud, for `dofAutoFocus`.
    private var cloudCenter: SIMD3<Float> = .zero
    /// World-space radius (half bounding diagonal) of the loaded cloud, used to
    /// scale the sine-displacement amplitude/frequency so the demo is visible on
    /// clouds of any extent. Defaults to the fixture's ~unit-cube radius.
    private var cloudRadius: Float = 0.87

    // Byte-compatible with the embedded .metal `CameraUniforms` / `DofParams`
    // (`_pad` keeps size == stride == the Metal struct size on both sides).
    struct DofCameraUniforms {
        var modelView: simd_float4x4 = matrix_identity_float4x4
        var invModelView: simd_float4x4 = matrix_identity_float4x4
        var near: Float = 0.01
        var far: Float = 100
        var focusDistance: Float = 1
        var _pad: Float = 0
    }

    struct DofParams {
        var apertureRadius: Float = 0
        var focalPx: Float = 0
        var maxDefocus: Float = 0.85
        var frameIndex: UInt32 = 0
        var blades: Int32 = 0
        var _pad: Float = 0
    }

    /// Byte-compatible with the post-process kernel's `DofPostUniforms`
    /// (float4x4 = 64 B at 16 B alignment, then 4 floats, then 4 words → 96 B,
    /// size == stride on both sides).
    struct DofPostUniforms {
        var invProjection: simd_float4x4 = matrix_identity_float4x4
        var apertureRadius: Float = 0
        var focusDistance: Float = 1
        var focalPx: Float = 0
        var maxCocPx: Float = 24
        var sampleCount: UInt32 = 32
        var frameIndex: UInt32 = 0
        var blades: Int32 = 0
        /// Aperture area / r² — π for a circle, ½·n·sin(2π/n) for an n-gon. The
        /// gather divides each tap's coverage by its splat area to conserve energy.
        var areaFactor: Float = .pi
    }

    init(initialCOPCURLs: [URL] = []) {
        self.initialCOPCURLs = initialCOPCURLs
        let device = MTLCreateSystemDefaultDevice()!
        let context = Context(
            device: device,
            sampleCount: 1,
            colorPixelFormat: .bgra8Unorm,
            depthPixelFormat: .depth32Float
        )
        rasteriser = PointRasteriser(context: context)
        pointCloud = PointRasteriserPointCloud(
            context: context,
            packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 64) // ≈262k points
        )
        super.init(context: context)
    }

    override func setup() {
        renderer.setClearColor([0.025, 0.028, 0.034, 1.0])
        rasteriser.addPointCloud(pointCloud)
        camera.lookAt(target: .zero)
        let controller = PerspectiveCameraController(camera: camera, view: metalView)
        controller.defaultDistance = 2.4
        controller.enable()
        cameraController = controller

        // Write the demo kernel to a temp file and build a (live) DisplacementPass.
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("PointRasteriserExampleDisplacement.metal")
        try? Self.displacementKernel.write(to: url, atomically: true, encoding: .utf8)
        displacementPass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, live: true)
        displacementPass?.bindUserBuffers = { [weak self] encoder in
            guard let self else { return }
            var t = self.displaceTime
            // Amplitude/frequency are authored in cloud-radius-relative units and
            // scaled to world here, so one slider setting reads the same on the
            // unit-cube fixture and a 100 m COPC scene.
            let radius = max(self.cloudRadius, 1e-4)
            var amplitude = self.appState.sineDisplacementAmplitude * radius
            var frequency = self.appState.sineDisplacementFrequency / radius
            encoder.setBytes(&t, length: MemoryLayout<Float>.stride, index: DisplacementPass.bufferUser0)
            encoder.setBytes(&amplitude, length: MemoryLayout<Float>.stride, index: DisplacementPass.bufferUser1)
            encoder.setBytes(&frequency, length: MemoryLayout<Float>.stride, index: DisplacementPass.bufferUser2)
        }

        makeDofPasses()
        makeDofPostBokehPipeline()
        makeDofAccumulationPipeline()

        #if canImport(SwiftPDAL)
        if !initialCOPCURLs.isEmpty {
            loadCOPC(urls: initialCOPCURLs)
        }
        #endif
    }

    override func update(frame: FrameTime) throws {
        try super.update(frame: frame)
        cameraController?.update(frame: frame)
        rasteriser.configuration = appState.makeConfiguration()
        refreshLODTelemetry()
        #if canImport(SwiftPDAL)
        refreshStreamingTelemetry()
        #endif
    }

    /// Pull the front sweep's CPU-readable stats into `appState` for the settings UI.
    private func refreshLODTelemetry() {
        appState.lodSweepProgress = pointCloud.lodSweepProgress
        appState.lodCount = pointCloud.lodCount
        appState.lodOverflow = pointCloud.lodOverflow
        appState.lodOverflowed = pointCloud.lodOverflowed
        appState.lodSelectSkipped = rasteriser.lodSelectSkippedLastFrame > 0 && rasteriser.lodSelectRanLastFrame == 0
    }

    override func cleanup() throws {
        cameraController?.disable()
        cameraController = nil
        try super.cleanup()
    }

    override func draw(renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) throws {
        dofFrameIndex &+= 1
        // Sine-wave demo and DoF passes run first, into the same command
        // buffer, so the rasteriser's depth/color passes see this frame's
        // displacement/tint.
        if appState.sineDisplacementEnabled {
            displaceTime = Float(Date().timeIntervalSince(startDate))
            // cloud: nil → displace every loaded cloud (all imported PLYs), each
            // into its own displacementBuffer.
            displacementPass?.encode(commandBuffer: commandBuffer, cloud: nil)
        } else {
            // Safe every frame: releases the slot only if this pass owns it.
            displacementPass?.disable()
        }
        encodeDof(commandBuffer: commandBuffer)

        try renderer.draw(
            frame: frameTime,
            renderPassDescriptor: renderPassDescriptor,
            commandBuffer: commandBuffer,
            scene: scene,
            camera: camera
        )
        // Between the rasteriser's compute (run inside `renderer.draw`) and the
        // composite below: this is the only window where `rasteriser.outputTexture`
        // holds *this* frame's resolved image and can still be rewritten in place.
        encodePostDof(commandBuffer: commandBuffer)
        try rasteriser.draw(renderPassDescriptor: renderPassDescriptor, commandBuffer: commandBuffer)
    }

    override func resize(size: (width: Float, height: Float), scaleFactor: Float) {
        camera.aspect = size.width / size.height
        cameraController?.resize(size)
        renderer.resize(size)
        rasteriser.resize(size: size, scaleFactor: scaleFactor)
        currentViewport = SIMD2(size.width, size.height)
        currentScaleFactor = scaleFactor
    }

    // 'A' cycles the amortized LOD budget (0 = full sweep). 'R' restarts the sweep.
    override func keyDown(with event: NSEvent) -> Bool {
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "a":
            amortizeIndex = (amortizeIndex + 1) % amortizeBudgets.count
            let budget = amortizeBudgets[amortizeIndex]
            appState.lodPointsPerFrame = budget
            print("lodPointsPerFrame = \(budget) (0 = full sweep)")
            return true
        case "r":
            restartLODSweep()
            return true
        case "d":
            appState.sineDisplacementEnabled.toggle()
            print("sine displacement \(appState.sineDisplacementEnabled ? "on" : "off")")
            return true
        default:
            return false
        }
    }

    /// Abandon the in-flight LOD sweep and restart it from batch 0. Exposed
    /// for the settings UI's "Restart sweep" button.
    func restartLODSweep() {
        rasteriser.restartLODSweep()
        print("restarted LOD sweep")
    }

    // MARK: - PLY loading

    /// Convenience single-file entry point — loads `url` as a one-element set.
    func loadPLY(url: URL) {
        loadPLYs(urls: [url])
    }

    /// Parses one or more PLY files off the main thread, then installs them as
    /// **separate** clouds (all added to the rasteriser, which merges them each
    /// frame), replacing whatever set is currently loaded, and reframes the
    /// camera to the combined bounds. Per-file parse errors are surfaced through
    /// ``PointRasteriserExampleState/errorMessage`` and the file is skipped, so a
    /// selection with one bad file still loads the rest.
    func loadPLYs(urls: [URL]) {
        guard !urls.isEmpty else { return }
        appState.isLoading = true
        appState.errorMessage = nil
        Task.detached { [weak self] in
            guard let self else { return }
            // Parse every file to contiguous arrays off the main thread; the GPU
            // pack (the fast path) then runs on the main thread so even 40M+
            // point clouds load in a fraction of the old CPU pack.
            var parsed: [ParsedPLY] = []
            var parseSeconds = 0.0
            for url in urls {
                let shouldStop = url.startAccessingSecurityScopedResource()
                defer { if shouldStop { url.stopAccessingSecurityScopedResource() } }
                do {
                    let parseStart = Date()
                    let (positions, colors) = try PLYPointCloudLoader.loadArrays(url: url)
                    parseSeconds += Date().timeIntervalSince(parseStart)
                    parsed.append(ParsedPLY(name: url.lastPathComponent, positions: positions, colors: colors))
                } catch {
                    await MainActor.run {
                        self.appState.errorMessage = "PLY load failed (\(url.lastPathComponent)): \(error.localizedDescription)"
                    }
                }
            }
            let totalParseSeconds = parseSeconds
            await MainActor.run {
                self.installGPUPackedClouds(parsed, parseSeconds: totalParseSeconds)
            }
        }
    }

    /// One parsed PLY file, ready to GPU-pack on the main thread.
    private struct ParsedPLY {
        let name: String
        let positions: [SIMD3<Float>]
        let colors: [SIMD4<Float>]
    }

    /// Cached GPU packer (compiles the pack kernels once). Nil until first use.
    private var gpuPacker: GPUPacker?

    @MainActor
    private func installGPUPackedClouds(_ parsed: [ParsedPLY], parseSeconds: TimeInterval) {
        guard !parsed.isEmpty else {
            appState.isLoading = false
            return
        }
        do {
            let packer: GPUPacker
            if let existing = gpuPacker {
                packer = existing
            } else {
                packer = try GPUPacker(device: defaultContext.device)
                gpuPacker = packer
            }

            // Drop the current set (fixture / prior PLYs / any streams) before
            // appending the new clouds, so `pointCloud` is never a stale child.
            teardownLoadedClouds()
            #if canImport(SwiftPDAL)
            appState.isStreaming = false
            #endif

            let packStart = Date()
            var newClouds: [PointRasteriserPointCloud] = []
            var totalPoints = 0
            var combinedMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
            var combinedMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            for item in parsed {
                let cloud = PointRasteriserPointCloud.gpuPacked(
                    context: defaultContext, packer: packer, queue: defaultContext.commandQueue,
                    positions: item.positions, colors: item.colors, label: item.name
                )
                rasteriser.addPointCloud(cloud)
                newClouds.append(cloud)
                totalPoints += cloud.residentPointCount
                combinedMin = simd_min(combinedMin, cloud.sourceBoundsMin)
                combinedMax = simd_max(combinedMax, cloud.sourceBoundsMax)
            }
            let packSeconds = Date().timeIntervalSince(packStart)

            plyClouds = newClouds
            pointCloud = newClouds[0]
            frameCamera(toBoundsMin: combinedMin, boundsMax: combinedMax)
            rasteriser.restartLODSweep()
            appState.isLoading = false
            let label = parsed.count == 1 ? parsed[0].name : "\(parsed[0].name) +\(parsed.count - 1)"
            let fileWord = parsed.count == 1 ? "file" : "files"
            appState.status = "\(label) (\(totalPoints) pts across \(parsed.count) \(fileWord)) — parse \(String(format: "%.2f", parseSeconds))s, GPU pack \(String(format: "%.3f", packSeconds))s"
            appState.errorMessage = nil
            print("[loadPLYs] \(label): \(totalPoints) pts, \(parsed.count) \(fileWord), parse \(String(format: "%.2f", parseSeconds))s, GPU pack \(String(format: "%.3f", packSeconds))s")
        } catch {
            appState.isLoading = false
            appState.errorMessage = error.localizedDescription
        }
    }

    /// Remove every currently-loaded cloud from the rasteriser — the fixture /
    /// PLY set and (when the streaming module is present) all COPC streams — so a
    /// fresh import can append cleanly. `removePointCloud` is a no-op for a cloud
    /// that isn't a child, so the belt-and-suspenders `pointCloud` removal is
    /// safe even when it's already one of `plyClouds`.
    @MainActor
    private func teardownLoadedClouds() {
        #if canImport(SwiftPDAL)
        for adapter in streamingAdapters { adapter.close() }
        streamingAdapters.removeAll()
        for cloud in streamingClouds { rasteriser.removePointCloud(cloud) }
        streamingClouds.removeAll()
        #endif
        for cloud in plyClouds { rasteriser.removePointCloud(cloud) }
        plyClouds.removeAll()
        rasteriser.removePointCloud(pointCloud)
    }

    private func frameCamera(toBoundsMin boundsMin: SIMD3<Float>, boundsMax: SIMD3<Float>) {
        let center = (boundsMin + boundsMax) * 0.5
        let extent = boundsMax - boundsMin
        let radius = max(simd_length(extent) * 0.5, 0.01)
        let distance = radius / max(tan(camera.fov * 0.5 * .pi / 180.0), 0.001)
        let position = center + SIMD3<Float>(0, 0, distance * 1.35)

        // DoF: focus on the cloud centre by default; size the manual slider to fit.
        cloudCenter = center
        cloudRadius = radius
        let camDistance = simd_length(position - center)
        appState.dofFocus = camDistance
        appState.dofFocusMax = max(camDistance * 3, radius * 6)

        cameraController?.disable()
        camera.position = position
        camera.near = max(distance - radius * 3.0, 0.001)
        camera.far = distance + radius * 4.0
        camera.lookAt(target: center)
        cameraController?.defaultDistance = simd_length(position - center)
        cameraController?.defaultPosition = camera.position
        cameraController?.defaultOrientation = camera.orientation
        cameraController?.enable()
    }
}

// MARK: - Streaming (COPC)

#if canImport(SwiftPDAL)
extension PointRasteriserExampleRenderer {
    /// Pull each active adapter's residency telemetry into `appState` for the
    /// settings sheet + status overlay. No-op (and zeroes the fields) when
    /// nothing is streaming.
    private func refreshStreamingTelemetry() {
        guard !streamingAdapters.isEmpty else { return }
        for adapter in streamingAdapters {
            adapter.update(camera: camera, viewport: currentViewport)
        }
        // One scene-wide snapshot instead of a hand-rolled accumulator per field
        // — `merged` sums the counts, ORs the flags, and takes the weakest
        // residency state across the set.
        let t = StreamingResidencyTelemetry.merged(streamingAdapters.map(\.telemetry))
        appState.streamingChunks = t.residentChunks
        appState.streamingPoints = t.residentPoints
        appState.streamingFreeSlots = t.freeSlots
        appState.streamingPinnedChunks = t.pinnedResidentChunks
        appState.streamingPendingUploads = t.pendingUploadCount
        appState.streamingStarvedTicks = t.starvedTickCount
        appState.streamingDecodeMPS = t.decodedPointsPerSecond / 1_000_000
        appState.streamingDecodePending = t.decodePendingRequests
        appState.streamingDecodeInFlight = t.decodeInFlight
        if let notice = t.notices.first { appState.errorMessage = notice.description }
    }

    /// Live-retune the residency detail target (screen px per node; smaller =
    /// more detail). Applies to every open source without a re-open.
    func setStreamingTargetChunkPx(_ px: Float) {
        appState.streamingTargetChunkPx = px
        for adapter in streamingAdapters { adapter.setTargetChunkScreenSize(px) }
    }

    /// Convenience single-file entry point — loads `url` as a one-element set.
    func loadCOPC(url: URL) {
        loadCOPC(urls: [url])
    }

    /// Open one or more COPC LAZ files, each as its own streaming source /
    /// cloud / adapter, all added to the scene. Replaces whatever set is
    /// currently loaded (the previous streams and the PLY/fixture cloud are
    /// torn down first). The `streamingBudgetMB` total is split equally
    /// across the N sources so aggregate memory stays comparable to the
    /// single-file case, and the camera frames to the first source's bounds.
    func loadCOPC(urls: [URL]) {
        guard !urls.isEmpty else { return }
        Task.detached { [weak self] in
            guard let self else { return }
            // Tear down the existing set and split the budget on the main
            // actor before any source opens, so installs only ever append.
            let (perSourceBytes, residency) = await MainActor.run { () -> (Int, StreamingResidencyChoice) in
                let totalBytes = max(64, self.appState.streamingBudgetMB) * 1024 * 1024
                let perSourceBytes = max(1, totalBytes / urls.count)
                self.lastCOPCURLs = urls
                self.teardownLoadedClouds()
                self.appState.status = urls.count == 1
                    ? urls[0].lastPathComponent
                    : "\(urls[0].lastPathComponent) +\(urls.count - 1)"
                self.appState.errorMessage = nil
                self.appState.isStreaming = true
                self.appState.streamingChunks = 0
                self.appState.streamingPoints = 0
                self.appState.streamingFreeSlots = 0
                return (perSourceBytes, self.appState.streamingResidency)
            }
            await withTaskGroup(of: Void.self) { group in
                for url in urls {
                    group.addTask {
                        await self.openAndInstall(
                            url: url, budgetBytes: perSourceBytes,
                            residency: residency, cloudCount: urls.count
                        )
                    }
                }
            }
        }
    }

    private func openAndInstall(url: URL, budgetBytes: Int, residency: StreamingResidencyChoice, cloudCount: Int) async {
        let shouldStop = url.startAccessingSecurityScopedResource()
        defer {
            if shouldStop { url.stopAccessingSecurityScopedResource() }
        }
        do {
            // Parallel decode via reader pool + fast ticks. decodeConcurrency
            // = active core count; LAZ decompress is single-threaded per
            // chunk so going past cores doesn't help.
            let cores = max(2, ProcessInfo.processInfo.activeProcessorCount)
            let policy: SwiftPDAL.ResidencyPolicy =
                residency == .distance ? .distanceOnly : .frustumFirstThenHalo
            // Source-native coarse pinning: depth ≤ 2 nodes stay resident so the
            // scene always has low-density coverage ("briefly coarse", never
            // black). A negligible point fraction; the budget clears it easily.
            let opts = StreamingOptions(
                maxInFlightLoads: cores * 16,
                decodeConcurrency: cores,
                driverTickInterval: .milliseconds(16),
                residencyPolicy: policy,
                alwaysResidentDepth: 2
            )
            let source = try await SwiftPDAL.CopcStreamingPointCloudSource.open(url, options: opts)
            // Decode on the fast cores: views fill in about twice as fast, and
            // the adapter's per-tick upload budget keeps the render loop smooth.
            source.setDecodeWorkerPriority(.userInitiated)
            source.setBudget(budgetBytes)
            await MainActor.run {
                self.installStreamingSource(source, url: url, budgetBytes: budgetBytes, cloudCount: cloudCount)
            }
        } catch {
            // Also log to stdout — the HUD isn't visible when the app is
            // driven by launch arguments for capture sessions.
            print("[PointRasteriserExample] COPC open failed for \(url.path): \(error)")
            await MainActor.run {
                self.appState.errorMessage = "COPC open failed (\(url.lastPathComponent)): \(error.localizedDescription)"
            }
        }
    }

    func setStreamingBudget(MB: Int) {
        appState.streamingBudgetMB = MB
        // The slider means "total across all clouds" — split equally.
        let totalBytes = max(64, MB) * 1024 * 1024
        let perSourceBytes = max(1, totalBytes / max(1, streamingAdapters.count))
        for adapter in streamingAdapters { adapter.setBudget(bytes: perSourceBytes) }
    }

    /// Switching residency policy requires re-opening the sources — the
    /// driver reads the policy at construction. Re-opens the current set
    /// with the new choice; ~100 ms hiccup while the hierarchy is rescanned.
    func setResidency(_ choice: StreamingResidencyChoice) {
        appState.streamingResidency = choice
        if !lastCOPCURLs.isEmpty {
            loadCOPC(urls: lastCOPCURLs)
        }
    }

    @MainActor
    private func installStreamingSource(_ source: SwiftPDAL.CopcStreamingPointCloudSource, url: URL, budgetBytes: Int, cloudCount: Int) {
        // The set was already torn down in `loadCOPC(urls:)`; this only appends.
        let isFirst = streamingClouds.isEmpty

        // The source pre-shifts every chunk's positions by `info.originShift`
        // so they're small FP32-safe values centered near origin. We
        // deliberately do NOT bake originShift back into RasterFile.world —
        // that would re-translate to absolute world coords and the
        // subsequent `viewMatrix * world` would combine two huge
        // translations and lose precision. Render in shifted space; frame
        // the camera there too.
        let originShiftF = SIMD3<Float>(
            Float(source.info.originShift.x),
            Float(source.info.originShift.y),
            Float(source.info.originShift.z)
        )
        // Pool sizing (budget → slots, granularity headroom, threadgroup ceiling
        // divided across the open set) lives in the streaming target; see
        // `StreamingAdapter.slotCapacity(for:budgetBytes:sharingWith:)`.
        let cloud = StreamingAdapter.makeCloud(
            context: defaultContext,
            source: source.info,
            budgetBytes: budgetBytes,
            sharingWith: cloudCount
        )
        rasteriser.addPointCloud(cloud)
        streamingClouds.append(cloud)

        let adapter = StreamingAdapter(source: source, cloud: cloud)
        streamingAdapters.append(adapter)

        // Frame to (and point DoF at) the first cloud of the set. Each
        // dataset is pre-shifted to near-origin, so the others overlap it —
        // fine here.
        if isFirst {
            pointCloud = cloud
            let shiftedMin = source.info.bounds.min - originShiftF
            let shiftedMax = source.info.bounds.max - originShiftF
            frameCamera(toBoundsMin: shiftedMin, boundsMax: shiftedMax)
        }
    }
}
#endif

// MARK: - Thin-lens camera model
//
// The single source of truth for depth of field in this app. Both the per-point
// kernels below and any post-process DoF pass MUST derive their circle of
// confusion from this type, so the two agree pixel-for-pixel.

/// A thin lens derived from the live `PerspectiveCamera` plus the user's f-stop
/// / exaggeration knobs.
///
/// - `focalLength` `f = (sensorHeight / 2) / tan(fovY / 2)`, metres.
/// - `apertureRadius` `A = (f / (2N)) * cocScale`, metres.
/// - `focalPx` `(screenHeight_px / 2) * projectionMatrix[1][1]` — the same
///   pixels-per-view-unit-at-unit-depth convention the library's `Common.metal`
///   uses for world-space point sizing.
struct ThinLensModel {
    /// 24 mm — a fixed full-frame sensor height, in metres.
    static let sensorHeight: Float = 0.024
    /// CoC radius (px) at which a defocused point reaches full translucency.
    static let cocFadePx: Float = 8

    var focalLength: Float
    var apertureRadius: Float
    /// Sharp distance from the camera, in view-space (scene) units.
    var focusDistance: Float
    var focalPx: Float

    init(fovDegrees: Float, fStop: Float, cocScale: Float, focusDistance: Float, screenHeightPx: Float, projection11: Float) {
        let fovY = max(fovDegrees, 1e-3) * Float.pi / 180
        focalLength = (Self.sensorHeight / 2) / max(tan(fovY / 2), 1e-6)
        apertureRadius = (focalLength / (2 * max(fStop, 1e-3))) * max(cocScale, 0)
        self.focusDistance = max(focusDistance, 1e-3)
        focalPx = (screenHeightPx / 2) * projection11
    }

    /// CoC radius in pixels for a point at (positive) view depth `z`.
    func cocPixels(atViewDepth z: Float) -> Float {
        apertureRadius * abs(1 / max(z, 1e-4) - 1 / focusDistance) * focalPx
    }
}

// MARK: - Depth of field

extension PointRasteriserExampleRenderer {
    /// The thin lens for the current camera + DoF settings. Post-process DoF
    /// passes should read this rather than re-deriving anything.
    var thinLens: ThinLensModel {
        let focus = appState.dofAutoFocus
            ? simd_length(camera.worldPosition - cloudCenter)
            : appState.dofFocus
        return ThinLensModel(
            fovDegrees: camera.fov,
            fStop: appState.dofFStop,
            cocScale: appState.dofCocScale,
            focusDistance: focus,
            screenHeightPx: rasterHeightPx,
            projection11: camera.projectionMatrix[1][1]
        )
    }

    /// Height in pixels of the rasteriser's internal (possibly supersampled)
    /// render target — the `screenSize.y` the library's kernels see. Falls back
    /// to the drawable size before the first resize publishes a texture.
    private var rasterHeightPx: Float {
        if let h = rasteriser.outputTexture?.height, h > 0 { return Float(h) }
        return max(currentViewport.y * currentScaleFactor, 1)
    }

    /// Build the DoF passes from the embedded kernels (identical contract to
    /// Satin-ComputeRasteriser's DoF recipe — `SCR_DISPLACEMENT_KERNEL_BUFFERS`
    /// / `SCR_TINT_KERNEL_BUFFERS` and the `SCR_*_BUF_USER0/1` slots are
    /// unchanged). The displacement pass draws one thin-lens aperture sample per
    /// point per frame; the tint pass (in coverage / weighted-blended OIT mode)
    /// makes defocused points see-through so they blend instead of hard-occluding.
    /// Only one of the two realises translucency at a time — see ``encodeDof(commandBuffer:)``.
    func makeDofPasses() {
        guard let jURL = writeTempKernel(Self.dofLensScatterKernel, name: "PointRasteriserExampleDofLensScatter"),
              let tURL = writeTempKernel(Self.dofTranslucencyKernel, name: "PointRasteriserExampleDofTranslucency")
        else { return }
        let dp = DisplacementPass(rasteriser: rasteriser, kernelURL: jURL, live: false)
        dp.bindUserBuffers = { [weak self] enc in self?.bindDof(enc, user0: DisplacementPass.bufferUser0) }
        dofDisplacementPass = dp
        let tp = TintPass(rasteriser: rasteriser, kernelURL: tURL, live: false)
        tp.alphaIsCoverage = true // translucent defocus (OIT), not a colour mix
        tp.bindUserBuffers = { [weak self] enc in self?.bindDof(enc, user0: TintPass.bufferUser0) }
        dofTintPass = tp
    }

    /// Encode the DoF passes before the rasteriser draws (so the colour pass
    /// sees this frame's displacement + tint). Disables a pass when its
    /// toggle is off.
    func encodeDof(commandBuffer: MTLCommandBuffer) {
        // cloud: nil → apply DoF to every loaded cloud. `bindDof` binds the front
        // cloud's world/focus for all of them; imported PLYs share an identity
        // world matrix, so that's exact here. Encode-or-disable unconditionally:
        // slot ownership is per pass, so a disabled DoF pass leaves the sine
        // demo's displacement (claimed earlier in this same draw) alone.
        if appState.dofEnabled, appState.dofLensScatter {
            dofDisplacementPass?.encode(commandBuffer: commandBuffer, cloud: nil)
        } else {
            dofDisplacementPass?.disable()
        }
        // Translucent defocus has two implementations and the tint pass is only
        // one of them. On its own, "Translucent" routes the raster through
        // weighted-blended OIT. Combined with lens scatter we deliberately drop
        // the tint pass and let the scatter kernel discard points stochastically
        // instead: unordered OIT cannot win in that combination — points under
        // the occlusion threshold still depth-cull the background out of
        // existence, revealage `1 - e^(-Σα)` saturates under the dozens of
        // overlapping near-camera splats a scattered foreground produces, and the
        // count·α average lets the dense foreground swamp the background colour.
        // Stochastic transparency has none of those failure modes because every
        // frame is an ordinary opaque, depth-tested draw; the accumulator turns
        // the sequence into true alpha compositing. See `dofLensScatterKernel`.
        if appState.dofEnabled, appState.dofTranslucent, !appState.dofLensScatter {
            // Read at encode time and carried with the slot claim, so the slider
            // takes effect on the next frame.
            dofTintPass?.occlusionThreshold = appState.dofOcclusionThreshold
            dofTintPass?.encode(commandBuffer: commandBuffer, cloud: nil)
        } else {
            dofTintPass?.disable()
        }
    }

    /// Bind USER0 = per-cloud camera (modelView + its inverse + focus distance),
    /// USER1 = the thin-lens params, for whichever pass is encoding.
    private func bindDof(_ enc: MTLComputeCommandEncoder, user0: Int) {
        let fileWorld = pointCloud.files.first?.world ?? matrix_identity_float4x4
        let world = pointCloud.worldMatrix * fileWorld
        let lens = thinLens
        let modelView = camera.viewMatrix * world
        var cam = DofCameraUniforms(
            modelView: modelView,
            invModelView: simd_inverse(modelView),
            near: camera.near,
            far: camera.far,
            focusDistance: lens.focusDistance
        )
        withUnsafeBytes(of: &cam) { enc.setBytes($0.baseAddress!, length: $0.count, index: user0) }
        var dof = DofParams(
            apertureRadius: lens.apertureRadius,
            focalPx: lens.focalPx,
            // Drives the tint pass's alpha *and* the scatter kernel's stochastic
            // discard probability, so it must flow to both passes whenever
            // "Translucent" is on — which side consumes it is decided by which
            // pass `encodeDof` chose to encode, not by this binding.
            maxDefocus: appState.dofTranslucent ? appState.dofMaxDefocus : 0,
            frameIndex: dofFrameIndex,
            blades: Int32(appState.dofBlades)
        )
        withUnsafeBytes(of: &dof) { enc.setBytes($0.baseAddress!, length: $0.count, index: user0 + 1) }
    }

    private func writeTempKernel(_ source: String, name: String) -> URL? {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name).metal")
        do {
            try source.write(to: url, atomically: true, encoding: .utf8)
            return url
        } catch {
            appState.errorMessage = "DoF kernel write failed: \(error.localizedDescription)"
            return nil
        }
    }

    // USER0 = camera, USER1 = thin-lens params. The package's ScrSketchPreamble
    // prepends its preamble before compile (same macros as the sibling).
    //
    // Shared thin-lens helper source. A post-process DoF pass should concatenate
    // this string into its own kernel so both sides compute an identical CoC.
    static let dofThinLensMetalHelpers = """
    typedef struct {
        float4x4 modelView;
        float4x4 invModelView;
        float    near;
        float    far;
        float    focusDistance;
        float    _pad;
    } CameraUniforms;

    typedef struct {
        float apertureRadius;
        float focalPx;
        float maxDefocus;
        uint  frameIndex;
        int   blades;
        float _pad;
    } DofParams;

    // CoC radius in pixels at (positive) view depth z:
    //   coc_px = A * |1/z - 1/zf| * focalPx
    inline float dofCocPixels(float z, float apertureRadius, float focusDistance, float focalPx) {
        return apertureRadius * abs(1.0 / max(z, 1e-4) - 1.0 / max(focusDistance, 1e-3)) * focalPx;
    }

    inline uint dofHashU(uint x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    }
    inline float dofUnorm(uint x) { return float(x) * (1.0 / 4294967296.0); }

    // Two decorrelated uniforms from (pointIndex, frameIndex): a fresh aperture
    // sample every frame is what makes temporal accumulation converge.
    inline float2 dofHash2(uint i, uint frame) {
        const uint s = dofHashU(i * 747796405u + frame * 2891336453u + 1u);
        return float2(dofUnorm(dofHashU(s)), dofUnorm(dofHashU(s ^ 0x9e3779b9u)));
    }

    // A third uniform from (pointIndex, frameIndex) on its own stream: different
    // multipliers and an extra mixing round, so it can never alias `dofHash2`
    // for any (i, frame) pair. Used for the stochastic-transparency draw, which
    // must be independent of the aperture sample it sits next to.
    inline float dofHash1(uint i, uint frame) {
        const uint s = dofHashU(i * 2654435761u + frame * 1013904223u + 0x9e3779b9u);
        return dofUnorm(dofHashU(s ^ 0xa511e9b3u));
    }

    // Translucency ramp: a point fades in proportion to its blur radius,
    // saturating at kDofCocFadePx. Shared so the OIT tint pass and the
    // stochastic-discard scatter kernel agree exactly on "how see-through is
    // this point" — the two are alternative ways of realising the same alpha.
    //
    // Near-side only: see-through defocus is the aperture looking *around* an
    // occluder in front of the focal plane (the blurred-wire-fence effect). A
    // defocused surface at or beyond focus never turns transparent — its light
    // spreads laterally but the surface stays opaque — and fading it anyway
    // dissolves mid/far geometry into the background (dark fades wherever only
    // void lies behind). The gate eases in over 10% of the focus distance;
    // together with coc → 0 at the focal plane the product stays smooth.
    constant float kDofCocFadePx = 8.0;

    inline float dofTranslucency(float coc, float z, float focusDistance, float maxDefocus) {
        const float nearSide = saturate((focusDistance - z) / (0.1 * max(focusDistance, 1e-3)));
        return saturate(maxDefocus) * saturate(coc / kDofCocFadePx) * nearSide;
    }

    // Shirley/Chiu concentric mapping — uniform over the unit disc, low distortion.
    inline float2 dofSampleDisc(float2 u) {
        const float2 o = u * 2.0 - 1.0;
        if (o.x == 0.0 && o.y == 0.0) { return float2(0.0); }
        float r, theta;
        if (abs(o.x) > abs(o.y)) {
            r = o.x;
            theta = (M_PI_F * 0.25) * (o.y / o.x);
        } else {
            r = o.y;
            theta = M_PI_F * 0.5 - (M_PI_F * 0.25) * (o.x / o.y);
        }
        return r * float2(cos(theta), sin(theta));
    }

    // Uniform over a regular n-gon of circumradius 1: pick a triangle of the fan
    // from u.x (reusing its fractional part), then sample uniformly inside it.
    inline float2 dofSamplePolygon(float2 u, int blades) {
        const float n = float(blades);
        const float scaled = clamp(u.x, 0.0, 0.9999999) * n;
        const float k = floor(scaled);
        float a = scaled - k;
        float b = u.y;
        if (a + b > 1.0) { a = 1.0 - a; b = 1.0 - b; }
        const float sector = 2.0 * M_PI_F / n;
        const float a0 = k * sector;
        const float2 v1 = float2(cos(a0), sin(a0));
        const float2 v2 = float2(cos(a0 + sector), sin(a0 + sector));
        return v1 * a + v2 * b;
    }

    inline float2 dofSampleAperture(float2 u, int blades) {
        return blades >= 3 ? dofSamplePolygon(u, blades) : dofSampleDisc(u);
    }
    """

    /// Stochastic thin-lens aperture scatter. One sample per point per frame:
    /// the point is displaced in the view-space XY plane by
    /// `s * A * (1 - z/zf)`, whose screen projection is exactly `coc_px` at the
    /// aperture rim. Points at the focus plane don't move; the sign flip behind
    /// focus is correct and intentional.
    ///
    /// Also carries the *stochastic transparency* half of translucent defocus
    /// (Enderton et al.): when `maxDefocus > 0` — i.e. "Translucent" is on, which
    /// in this combination replaces the OIT tint pass — each point is dropped
    /// this frame with the same probability the tint pass would have used as its
    /// alpha. Every frame is then a plain opaque, correctly depth-sorted sample,
    /// and the accumulator averages them into true alpha compositing.
    static let dofLensScatterKernel = dofThinLensMetalHelpers + """

    kernel void computeDisplacement(
        SCR_DISPLACEMENT_KERNEL_BUFFERS,
        constant CameraUniforms &cam [[buffer(SCR_DISP_BUF_USER0)]],
        constant DofParams      &dof [[buffer(SCR_DISP_BUF_USER1)]],
        uint id [[thread_position_in_grid]])
    {
        RasterBatch batch; uint pointIndex, localOffset;
        if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
        const float z = max(-(cam.modelView * float4(p, 1.0)).z, 1e-4);
        // Stochastic transparency. pDrop is exactly the alpha the OIT tint kernel
        // would have written, spent as a per-frame coin instead of a blend weight:
        // the colour pass reads that alpha as `coverage = 1 - tint.a`, so a point's
        // opacity is 1 - pDrop and dropping it with probability pDrop is the
        // unbiased single-sample estimator of the same compositing. NaN removes it
        // from both the depth and the colour pass, leaving a fully opaque,
        // depth-correct frame — no revealage saturation, no occlusion-threshold
        // coupling, no count-weighted average swamping the background. maxDefocus is
        // 0 whenever "Translucent" is off, making this a no-op for plain scatter.
        const float pDrop = dofTranslucency(
            dofCocPixels(z, dof.apertureRadius, cam.focusDistance, dof.focalPx),
            z, cam.focusDistance, dof.maxDefocus
        );
        if (pDrop > 0.0 && dofHash1(pointIndex, dof.frameIndex) < pDrop) {
            displacements[pointIndex] = float3(NAN);
            return;
        }
        const float2 s = dofSampleAperture(dofHash2(pointIndex, dof.frameIndex), dof.blades);
        const float3 dView = float3(s * dof.apertureRadius * (1.0 - z / max(cam.focusDistance, 1e-3)), 0.0);
        displacements[pointIndex] = (cam.invModelView * float4(dView, 0.0)).xyz;
    }
    """

    /// Translucency from the same thin-lens CoC: a point fades in proportion to
    /// its blur radius, saturating at `cocFadePx` — but only on the near side of
    /// the focal plane (see `dofTranslucency`).
    static let dofTranslucencyKernel = dofThinLensMetalHelpers + """

    kernel void computeTint(
        SCR_TINT_KERNEL_BUFFERS,
        constant CameraUniforms &cam [[buffer(SCR_TINT_BUF_USER0)]],
        constant DofParams      &dof [[buffer(SCR_TINT_BUF_USER1)]],
        uint id [[thread_position_in_grid]])
    {
        RasterBatch batch; uint pointIndex, localOffset;
        if (!scr_resolveTintThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
        const float z = max(-(cam.modelView * float4(p, 1.0)).z, 1e-4);
        const float coc = dofCocPixels(z, dof.apertureRadius, cam.focusDistance, dof.focalPx);
        // alpha = coverage complement → rasteriser composites translucently.
        const float alpha = dofTranslucency(coc, z, cam.focusDistance, dof.maxDefocus);
        tints[pointIndex] = float4(0.0, 0.0, 0.0, alpha);
    }
    """
}

// MARK: - Post-DoF image chain (temporal accumulation)

/// Everything that changes the rasterised image and therefore invalidates an
/// in-flight accumulation. Compared each frame in ``PointRasteriserExampleRenderer/encodeDofAccumulation(commandBuffer:)``.
private struct DofAccumulationKey {
    var viewMatrix: simd_float4x4
    var projectionMatrix: simd_float4x4
    var configuration: PointRasteriserConfiguration
    var width: Int
    var height: Int
    var apertureRadius: Float
    var focusDistance: Float
    var focalPx: Float
    var maxDefocus: Float
    var occlusionThreshold: Float
    var blades: Int
    var translucent: Bool
    var lensScatter: Bool
    var postBokeh: Bool
    var postSampleCount: Int
    var postMaxCocPx: Float
    var cloudSignature: UInt64
    var lodSweepProgress: Float

    /// Tolerant compare: the orbit controller eases asymptotically, so an exact
    /// float compare would keep resetting for seconds after the mouse stops.
    func matches(_ other: DofAccumulationKey) -> Bool {
        guard width == other.width, height == other.height,
              blades == other.blades,
              translucent == other.translucent,
              lensScatter == other.lensScatter,
              postBokeh == other.postBokeh,
              postSampleCount == other.postSampleCount,
              postMaxCocPx == other.postMaxCocPx,
              cloudSignature == other.cloudSignature,
              lodSweepProgress == other.lodSweepProgress,
              configuration == other.configuration
        else { return false }
        guard Self.close(viewMatrix, other.viewMatrix),
              Self.close(projectionMatrix, other.projectionMatrix)
        else { return false }
        return Self.close(apertureRadius, other.apertureRadius)
            && Self.close(focusDistance, other.focusDistance)
            && Self.close(focalPx, other.focalPx)
            && Self.close(maxDefocus, other.maxDefocus)
            && Self.close(occlusionThreshold, other.occlusionThreshold)
    }

    /// Relative-plus-absolute tolerance so the test behaves the same on a
    /// unit-cube fixture and a 100 m COPC scene.
    private static func close(_ a: Float, _ b: Float, tolerance: Float = 1e-5) -> Bool {
        abs(a - b) <= tolerance * max(1, max(abs(a), abs(b)))
    }

    private static func close(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
        for i in 0 ..< 4 {
            let delta = simd_reduce_max(simd_abs(a[i] - b[i]))
            let scale = max(simd_reduce_max(simd_abs(a[i])), simd_reduce_max(simd_abs(b[i])))
            if delta > 1e-5 * max(1, scale) { return false }
        }
        return true
    }
}

extension PointRasteriserExampleRenderer {
    /// Compute work that runs on the rasteriser's *resolved image*, encoded
    /// between `renderer.draw(…)` (which internally runs the rasteriser's
    /// compute and publishes `outputTexture`) and `rasteriser.draw(…)` (which
    /// composites `outputTexture` to the drawable).
    ///
    /// SEAM: additional post-process passes (e.g. a screen-space DoF gather)
    /// slot in at the marked line — they must run **before**
    /// ``encodeDofAccumulation(commandBuffer:)``, which averages whatever this
    /// chain finally produced.
    func encodePostDof(commandBuffer: MTLCommandBuffer) {
        encodeDofPostBokeh(commandBuffer: commandBuffer)
        encodeDofAccumulation(commandBuffer: commandBuffer)
    }

    /// Compile the in-place accumulation kernel. Raw Metal on purpose: it works
    /// on the output image, not on points, so none of the library's per-point
    /// pass machinery applies.
    func makeDofAccumulationPipeline() {
        guard dofAccumulationPipeline == nil else { return }
        do {
            let library = try defaultContext.device.makeLibrary(source: Self.dofAccumulationKernel, options: nil)
            guard let fn = library.makeFunction(name: "dofAccumulate") else { return }
            dofAccumulationPipeline = try defaultContext.device.makeComputePipelineState(function: fn)
        } catch {
            appState.errorMessage = "DoF accumulation kernel failed: \(error.localizedDescription)"
        }
    }

    /// Fold this frame's `outputTexture` into an rgba32Float running sum and
    /// write `sum / count` back in place, so a static view converges on the
    /// ground-truth bokeh the one-sample-per-frame aperture scatter approximates.
    private func encodeDofAccumulation(commandBuffer: MTLCommandBuffer) {
        // Accumulating only makes sense while a stochastic DoF stage is what's
        // producing the noise — the per-point aperture scatter, the post-process
        // gather's per-pixel spiral jitter, or both. The sine demo re-displaces
        // every frame, so the image is never static and accumulation would just
        // smear it.
        let wants = appState.dofEnabled
            && (appState.dofLensScatter || appState.dofPostBokeh)
            && appState.dofAccumulate
            && !appState.sineDisplacementEnabled

        guard wants,
              let pipeline = dofAccumulationPipeline,
              let color = rasteriser.outputTexture
        else {
            resetDofAccumulation()
            return
        }

        // Reset inputs — every input that can change the rasterised image:
        //   • camera view matrix (orbit/pan/dolly)      — tolerant compare
        //   • camera projection matrix (fov/aspect/near/far, i.e. resize too)
        //   • the whole PointRasteriserConfiguration the app rebuilds each frame
        //     (render mode, point sizing, LOD, hole fill, motion blur, colorize,
        //     background, depth tolerance, rejection, AA … all of it)
        //   • drawable / render-target size (texture dimensions)
        //   • thin-lens parameters: aperture radius (f-stop, CoC scale, fov),
        //     focus distance (autofocus target or manual slider), focal px
        //   • the tint side: translucency toggle + max defocus
        //   • aperture shape (blade count)
        //   • lens-scatter toggle
        //   • the post-process gather: its toggle, tap count and max CoC — all
        //     three change the image, so an unkeyed change would smear the new
        //     look into the old average
        //   • loaded clouds: count + each cloud's contentGeneration (PLY import,
        //     COPC chunk residency changes, fixture teardown)
        //   • LOD sweep progress (an amortized sweep changes the image per frame)
        // Deliberately NOT in the key: dofFrameIndex — a fresh aperture sample
        // per frame is exactly what we are averaging over.
        let key = makeDofAccumulationKey(width: color.width, height: color.height)
        if dofAccumulationKey?.matches(key) != true {
            dofAccumulatedFrames = 0
        }
        dofAccumulationKey = key

        // (Re)allocate the sum texture on size change.
        if dofSumTexture?.width != color.width || dofSumTexture?.height != color.height {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba32Float, width: color.width, height: color.height, mipmapped: false
            )
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = .private
            dofSumTexture = defaultContext.device.makeTexture(descriptor: desc)
            dofSumTexture?.label = "DoF Accumulation Sum"
            dofAccumulatedFrames = 0
        }
        guard let sum = dofSumTexture else { return }

        // mode 0 = seed the sum with this frame, 1 = add this frame, 2 = capped
        // (stop adding, keep displaying the running average).
        var mode: UInt32
        if dofAccumulatedFrames >= Self.dofMaxAccumulatedFrames {
            mode = 2
        } else {
            mode = dofAccumulatedFrames == 0 ? 0 : 1
            dofAccumulatedFrames += 1
        }
        var count = UInt32(max(dofAccumulatedFrames, 1))
        // Only on change: an unconditional write would invalidate the settings
        // view every frame once accumulation has capped out.
        if appState.dofAccumulatedFrames != dofAccumulatedFrames {
            appState.dofAccumulatedFrames = dofAccumulatedFrames
        }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "DoF Accumulation"
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(color, index: 0)
        encoder.setTexture(sum, index: 1)
        encoder.setBytes(&mode, length: MemoryLayout<UInt32>.stride, index: 0)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 1)
        let tg = MTLSize(width: 8, height: 8, depth: 1)
        let groups = MTLSize(
            width: (color.width + tg.width - 1) / tg.width,
            height: (color.height + tg.height - 1) / tg.height,
            depth: 1
        )
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        encoder.endEncoding()
    }

    private func resetDofAccumulation() {
        guard dofAccumulatedFrames != 0 || dofAccumulationKey != nil else { return }
        dofAccumulatedFrames = 0
        dofAccumulationKey = nil
        appState.dofAccumulatedFrames = 0
    }

    private func makeDofAccumulationKey(width: Int, height: Int) -> DofAccumulationKey {
        var signature: UInt64 = 0
        var cloudCount: UInt64 = 0
        for cloud in accumulationRelevantClouds {
            signature = signature &* 0x100_0000_01b3 ^ cloud.contentGeneration
            cloudCount &+= 1
        }
        let lens = thinLens
        return DofAccumulationKey(
            viewMatrix: camera.viewMatrix,
            projectionMatrix: camera.projectionMatrix,
            configuration: rasteriser.configuration,
            width: width,
            height: height,
            apertureRadius: lens.apertureRadius,
            focusDistance: lens.focusDistance,
            focalPx: lens.focalPx,
            maxDefocus: appState.dofTranslucent ? appState.dofMaxDefocus : 0,
            // Mirrors `encodeDof`'s gate: the tint pass only runs (and this
            // threshold only affects the image) in the OIT branch, so dragging a
            // slider that is inert in stochastic mode must not reset the average.
            occlusionThreshold: appState.dofTranslucent && !appState.dofLensScatter
                ? appState.dofOcclusionThreshold : 0,
            blades: appState.dofBlades,
            translucent: appState.dofTranslucent,
            lensScatter: appState.dofLensScatter,
            postBokeh: appState.dofEnabled && appState.dofPostBokeh,
            postSampleCount: appState.dofSampleCount,
            postMaxCocPx: appState.dofMaxCocPx,
            cloudSignature: signature &* 0x100_0000_01b3 ^ cloudCount,
            lodSweepProgress: pointCloud.lodSweepProgress
        )
    }

    /// Every cloud the rasteriser will merge this frame — the front cloud plus
    /// any imported PLYs and (when built) open COPC streams.
    private var accumulationRelevantClouds: [PointRasteriserPointCloud] {
        var clouds: [PointRasteriserPointCloud] = [pointCloud]
        clouds.append(contentsOf: plyClouds)
        #if canImport(SwiftPDAL)
        clouds.append(contentsOf: streamingClouds)
        #endif
        return clouds
    }

    private static let dofAccumulationKernel = """
    #include <metal_stdlib>
    using namespace metal;

    // mode: 0 = seed, 1 = add this frame, 2 = capped (display the average only).
    kernel void dofAccumulate(
        texture2d<float, access::read_write> color [[texture(0)]],
        texture2d<float, access::read_write> sum   [[texture(1)]],
        constant uint &mode  [[buffer(0)]],
        constant uint &count [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= color.get_width() || gid.y >= color.get_height()) { return; }
        const float inv = 1.0 / float(max(count, 1u));
        if (mode == 2u) {
            color.write(sum.read(gid) * inv, gid);
            return;
        }
        const float4 c = color.read(gid);
        const float4 s = (mode == 0u) ? c : (sum.read(gid) + c);
        sum.write(s, gid);
        color.write(s * inv, gid);
    }
    """
}

// MARK: - Post-process bokeh (scatter-as-gather)

extension PointRasteriserExampleRenderer {
    /// Compile the gather kernel and its two tile-prepass kernels (one library,
    /// one compile). Cached — never recompiled per frame.
    func makeDofPostBokehPipeline() {
        guard dofPostBokehPipeline == nil else { return }
        do {
            let library = try defaultContext.device.makeLibrary(source: Self.dofPostBokehKernel, options: nil)
            guard let gather = library.makeFunction(name: "dofPostBokeh"),
                  let tileMax = library.makeFunction(name: "dofTileMaxCoc"),
                  let tileDilate = library.makeFunction(name: "dofTileDilate")
            else { return }
            let device = defaultContext.device
            dofTileMaxPipeline = try device.makeComputePipelineState(function: tileMax)
            dofTileDilatePipeline = try device.makeComputePipelineState(function: tileDilate)
            dofPostBokehPipeline = try device.makeComputePipelineState(function: gather)
        } catch {
            appState.errorMessage = "DoF bokeh kernel failed: \(error.localizedDescription)"
        }
    }

    /// Blur the resolved image by its per-pixel circle of confusion.
    ///
    /// The kernel reads *copies* of the published colour + depth textures and
    /// writes `rasteriser.outputTexture` in place (a gather cannot read the
    /// texture it is rewriting). `depthTexture` is left as the rasteriser
    /// produced it **except** on pixels that were background (depth 0) and have
    /// now received foreground bokeh: the library's depth-aware composite
    /// discards depth-0 pixels, so without publishing a depth there the blur
    /// would stay clipped to the original silhouette — exactly the spill this
    /// pass exists to produce. Those writes are safe: resolve + hole fill
    /// rewrite every depth pixel from scratch next frame.
    private func encodeDofPostBokeh(commandBuffer: MTLCommandBuffer) {
        guard appState.dofEnabled, appState.dofPostBokeh,
              appState.dofMaxCocPx >= 1,
              let pipeline = dofPostBokehPipeline,
              let tileMaxPipeline = dofTileMaxPipeline,
              let tileDilatePipeline = dofTileDilatePipeline,
              let color = rasteriser.outputTexture,
              let depth = rasteriser.depthTexture,
              color.width > 0, color.height > 0,
              depth.width == color.width, depth.height == color.height
        else { return }

        guard let colorCopy = dofPostScratch(
            like: color, cache: &dofPostColorCopy, label: "DoF Bokeh Color Copy"
        ), let depthCopy = dofPostScratch(
            like: depth, cache: &dofPostDepthCopy, label: "DoF Bokeh Depth Copy"
        ) else { return }

        // Tile grid: one texel per Self.dofTilePx × Self.dofTilePx pixel tile.
        let tilePx = Self.dofTilePx
        let tilesWide = (color.width + tilePx - 1) / tilePx
        let tilesHigh = (color.height + tilePx - 1) / tilePx
        guard let tileMax = dofPostScratch(
            width: tilesWide, height: tilesHigh, pixelFormat: .r16Float,
            cache: &dofTileMaxTexture, label: "DoF Bokeh Tile Max CoC"
        ), let tileDilated = dofPostScratch(
            width: tilesWide, height: tilesHigh, pixelFormat: .r16Float,
            cache: &dofTileDilatedTexture, label: "DoF Bokeh Tile CoC Dilated"
        ) else { return }

        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.label = "DoF Bokeh Copy"
        blit.copy(from: color, to: colorCopy)
        blit.copy(from: depth, to: depthCopy)
        blit.endEncoding()

        let lens = thinLens
        let blades = appState.dofBlades
        var uniforms = DofPostUniforms(
            invProjection: simd_inverse(camera.projectionMatrix),
            apertureRadius: lens.apertureRadius,
            focusDistance: lens.focusDistance,
            focalPx: lens.focalPx,
            maxCocPx: max(appState.dofMaxCocPx, 1),
            sampleCount: UInt32(max(appState.dofSampleCount, 1)),
            frameIndex: dofFrameIndex,
            blades: Int32(blades),
            areaFactor: blades >= 3
                ? 0.5 * Float(blades) * sin(2 * .pi / Float(blades))
                : .pi
        )

        // One serial-dispatch encoder: Metal orders the three dispatches and
        // inserts the read-after-write barriers between them.
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "DoF Post Bokeh"
        withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }

        let tileTG = MTLSize(width: 8, height: 8, depth: 1)
        let tileGroups = MTLSize(
            width: (tilesWide + tileTG.width - 1) / tileTG.width,
            height: (tilesHigh + tileTG.height - 1) / tileTG.height,
            depth: 1
        )

        // Pass 1: per-tile max CoC over geometry pixels (background contributes 0).
        encoder.setComputePipelineState(tileMaxPipeline)
        encoder.setTexture(depthCopy, index: 0)
        encoder.setTexture(tileMax, index: 1)
        encoder.dispatchThreadgroups(tileGroups, threadsPerThreadgroup: tileTG)

        // Pass 2: dilate by the reach of the widest splat, so background tiles
        // near a silhouette inherit the neighbouring geometry's CoC.
        encoder.setComputePipelineState(tileDilatePipeline)
        encoder.setTexture(tileMax, index: 0)
        encoder.setTexture(tileDilated, index: 1)
        encoder.dispatchThreadgroups(tileGroups, threadsPerThreadgroup: tileTG)

        // Pass 3: full-res gather with a per-tile local search radius.
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(colorCopy, index: 0)
        encoder.setTexture(depthCopy, index: 1)
        encoder.setTexture(color, index: 2)
        encoder.setTexture(depth, index: 3)
        encoder.setTexture(tileDilated, index: 4)
        let tg = MTLSize(width: 8, height: 8, depth: 1)
        let groups = MTLSize(
            width: (color.width + tg.width - 1) / tg.width,
            height: (color.height + tg.height - 1) / tg.height,
            depth: 1
        )
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        encoder.endEncoding()
    }

    /// Pixel size of one CoC tile. Must match `kDofTilePx` in the kernel source.
    static let dofTilePx = 16

    /// A private scratch texture matching `source`, (re)allocated whenever the
    /// render scale changes the published texture size — same lifecycle as the
    /// accumulation sum texture.
    private func dofPostScratch(
        like source: MTLTexture,
        cache: inout MTLTexture?,
        label: String
    ) -> MTLTexture? {
        dofPostScratch(
            width: source.width, height: source.height, pixelFormat: source.pixelFormat,
            cache: &cache, label: label
        )
    }

    /// Same lifecycle, explicit size — the tile textures are a fraction of the
    /// published texture's resolution.
    private func dofPostScratch(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat,
        cache: inout MTLTexture?,
        label: String
    ) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if let existing = cache,
           existing.width == width,
           existing.height == height,
           existing.pixelFormat == pixelFormat
        {
            return existing
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        let texture = defaultContext.device.makeTexture(descriptor: desc)
        texture?.label = label
        cache = texture
        return texture
    }

    /// Scatter-as-gather bokeh: a 16×16 tile CoC prepass (max + dilate) followed
    /// by one full-res gather.
    ///
    /// Each output pixel C gathers the neighbours whose own splat covers it
    /// (`cocT >= dist`), weighting each by `coverage / splatArea` so a wide,
    /// dim splat and a tight, bright one carry the same energy. Contributions
    /// are binned into two layers by relative view depth — foreground (nearer
    /// than C) and everything else — and the foreground layer is composited
    /// *over* the rest, which is what stops a blurred background from bleeding
    /// across a sharp silhouette.
    ///
    /// The layers are accumulated as **absolute energy**, never normalised by
    /// accumulated weight. Normalising forced every geometry pixel to full
    /// opacity, so a heavily blurred object kept a hard cookie-cutter edge: 100 %
    /// opaque up to its last silhouette pixel, ~50 % one pixel outside. With
    /// energy units a pixel *inside* the silhouette fades too — its own light
    /// scatters away and only about half is replaced by neighbours — so the edge
    /// profile is symmetric across the silhouette, which is what defocus
    /// actually looks like.
    static let dofPostBokehKernel = """
    #include <metal_stdlib>
    using namespace metal;

    """ + dofThinLensMetalHelpers + """


    typedef struct {
        float4x4 invProjection;
        float apertureRadius;
        float focusDistance;
        float focalPx;
        float maxCocPx;
        uint  sampleCount;
        uint  frameIndex;
        int   blades;
        float areaFactor;
    } DofPostUniforms;

    // Stand-in for +inf on background pixels (no geometry): larger than any
    // plausible view depth, so every tap classifies as foreground against it.
    constant float kDofFarZ = 1e20;
    // Relative depth band within which a tap counts as the same surface as the
    // centre. Relative (not absolute) so it behaves identically on a unit-cube
    // fixture and a 100 m scan.
    constant float kDofDepthEps = 0.03;
    constant float kDofGoldenAngle = 2.39996323;
    // Tile edge in pixels for the CoC prepass. Must match `dofTilePx` in Swift.
    constant uint kDofTilePx = 16u;

    // View-space distance (positive) from a reverse-Z NDC depth. Only z matters:
    // for any perspective/orthographic projection the inverse maps (0,0,d,1) to a
    // point whose z/w is the depth of the whole d-plane.
    inline float dofPostViewZ(float ndcDepth, float4x4 invProjection) {
        const float4 v = invProjection * float4(0.0, 0.0, ndcDepth, 1.0);
        const float w = (abs(v.w) < 1e-9) ? 1e-9 : v.w;
        return max(-v.z / w, 1e-4);
    }

    // Radius of a regular n-gon of circumradius 1 in direction `angle`
    // (1 at a vertex, cos(pi/n) at an edge midpoint). Circle => 1.
    inline float dofPostApertureRadius(float angle, int blades) {
        if (blades < 3) { return 1.0; }
        const float n = float(blades);
        const float sector = 2.0 * M_PI_F / n;
        const float a = angle - sector * floor(angle / sector);
        return cos(M_PI_F / n) / max(cos(a - 0.5 * sector), 1e-3);
    }

    // Prepass A. One thread per tile, 16x16 depth reads: the largest CoC any
    // geometry pixel in the tile splats. Background pixels contribute nothing.
    kernel void dofTileMaxCoc(
        texture2d<float, access::read>  srcDepth [[texture(0)]],
        texture2d<float, access::write> tileOut  [[texture(1)]],
        constant DofPostUniforms &u [[buffer(0)]],
        uint2 tid [[thread_position_in_grid]])
    {
        if (tid.x >= tileOut.get_width() || tid.y >= tileOut.get_height()) { return; }
        const uint x1 = min(tid.x * kDofTilePx + kDofTilePx, srcDepth.get_width());
        const uint y1 = min(tid.y * kDofTilePx + kDofTilePx, srcDepth.get_height());
        float m = 0.0;
        for (uint y = tid.y * kDofTilePx; y < y1; ++y) {
            for (uint x = tid.x * kDofTilePx; x < x1; ++x) {
                const float d = srcDepth.read(uint2(x, y)).r;
                if (!(d > 0.0)) { continue; }
                const float z = dofPostViewZ(d, u.invProjection);
                const float coc = dofCocPixels(z, u.apertureRadius, u.focusDistance, u.focalPx);
                m = max(m, min(coc, u.maxCocPx));
            }
        }
        tileOut.write(float4(m), tid);
    }

    // Prepass B. Max over a tile neighbourhood wide enough that any splat
    // reaching into this tile is accounted for — so a background tile next to a
    // blurred silhouette inherits that silhouette's CoC and still gathers it.
    // The +1 tile of slack covers the case where a maxCocPx-wide splat starting
    // mid-tile crosses one more tile boundary than ceil(maxCocPx / tile).
    kernel void dofTileDilate(
        texture2d<float, access::read>  tileIn  [[texture(0)]],
        texture2d<float, access::write> tileOut [[texture(1)]],
        constant DofPostUniforms &u [[buffer(0)]],
        uint2 tid [[thread_position_in_grid]])
    {
        const int tilesX = int(tileOut.get_width());
        const int tilesY = int(tileOut.get_height());
        if (int(tid.x) >= tilesX || int(tid.y) >= tilesY) { return; }
        const int r = int(ceil(max(u.maxCocPx, 0.0) / float(kDofTilePx))) + 1;
        float m = 0.0;
        for (int dy = -r; dy <= r; ++dy) {
            const int y = clamp(int(tid.y) + dy, 0, tilesY - 1);
            for (int dx = -r; dx <= r; ++dx) {
                const int x = clamp(int(tid.x) + dx, 0, tilesX - 1);
                m = max(m, tileIn.read(uint2(uint(x), uint(y))).r);
            }
        }
        tileOut.write(float4(m), tid);
    }

    // Energy invariants this gather must satisfy (hand-checked; A = areaFactor):
    //
    // (1) In-focus interior pixel. rC = 0 -> eSelf = 1, every neighbour's splat
    //     has rT = 0 so coverage = saturate(0.5 - dist) = 0 at dist >= 1. The
    //     rest layer is exactly (a*rgb, a) and the un-premultiply gives back c0
    //     bit for bit. (The tile prepass short-circuits this case anyway.)
    //
    // (2) Deep interior of a uniformly blurred surface of radius r, alpha a.
    //     The tap sum estimates the integral of w over the disc minus the
    //     dist < 0.5 hole: (integral of coverage dA - pi/4) / (A r^2 + 1), and
    //     the integral of coverage over the plane is A r^2 + pi/12. eSelf adds
    //     1 / (A r^2 + 1). Total = (A r^2 + pi/12 - pi/4 + 1) / (A r^2 + 1),
    //     which -> 1 as r grows: brightness unchanged, no normalisation needed.
    //     (r = 4, circle: (50.27 + 0.26 - 0.79 + 1) / 51.27 = 0.988.)
    //
    // (3) Pixel exactly on the silhouette of a heavily blurred object. Only the
    //     geometry half-plane contributes, so the tap sum is half of (2)'s, and
    //     eSelf ~ 1/(A r^2 + 1) ~ 0. Alpha ~ 0.5 a — the same value the pixel
    //     one step *outside* the silhouette gets, so the edge profile is
    //     symmetric instead of a cookie cutter.
    //
    // (4) Mildly blurred pixel inside a tile dominated by something else.
    //     rC = 1 (A = pi), R = 24 from the tile max, N = 32. Only neighbours
    //     within dist <= rT + 0.5 = 1.5 reach the centre, and the coverage-
    //     weighted extent of that reach is
    //     integral over 0.5..1.5 of (1.5 - r) 2 pi r dr = 2.62 px^2, so the
    //     true rest-layer value is (2.62 + 1) / (pi + 1) = 0.874 a — invariant
    //     (2) evaluated at r = 1.
    //
    //     Single zone (the old scheme) sampled that reach with
    //     N (1.5^2 / 24.5^2) = 0.12 taps per frame and gave each landing tap
    //     e = pi 24.5^2 / 32 / (pi + 1) = 14.2 a. So ~89 % of frames returned
    //     just eSelf = 0.24 a and ~11 % returned a spike the per-layer
    //     `if (layer.a > 1) layer *= 1/layer.a` truncated to 1 a. Truncating
    //     the tall tail while leaving the zeros alone is a *biased* estimator:
    //     the accumulator converged to ~0.89 (0.24) + 0.11 (1.0) = 0.33 a
    //     instead of 0.874 a — the dark swaths on near facades and the darkened
    //     silhouette edges.
    //
    //     Two zones: rIn = 2 rC + 1 = 3, nIn = 16 taps over a 3 px disc. The
    //     sqrt spacing puts exactly nIn (1.5^2 / 3^2) = 4 taps inside the reach
    //     every frame (~3.6 of them past the dist < 0.5 hole), each worth at
    //     most e = pi 3^2 / 16 / (pi + 1) = 0.43 a. Per-frame totals now run
    //     0.68..1.11 a (over the radial jitter) instead of {0.24 a, 14.5 a}: the
    //     clamp is no longer load-bearing — it trims the top ~10 % of the range
    //     by at most 11 %, so the accumulator converges to 0.863 a against a
    //     true 0.874 a. The outer annulus, meanwhile, still carries the genuine
    //     wide-CoC spill: a rT = 24 neighbour is worth
    //     pi (24.5^2 - 3^2) / 16 / (pi 24^2 + 1) = 0.064 a per tap.
    //
    //     Stratification keeps the estimator unbiased because the zones are
    //     disjoint and exhaustive: the inner taps are an unbiased MC estimate of
    //     the integral of w dA over the disc of radius rIn, the outer taps an
    //     unbiased estimate over the annulus rIn..searchRadius, and the two
    //     sub-integrals sum to the whole. Only the variance is redistributed.
    //     When rIn reaches searchRadius (uniformly blurred interiors, and every
    //     background centre, where rC = R) the split collapses to the original
    //     single full-budget zone, so (1)-(3) are unchanged.
    kernel void dofPostBokeh(
        texture2d<float, access::read>  srcColor [[texture(0)]],
        texture2d<float, access::read>  srcDepth [[texture(1)]],
        texture2d<float, access::write> dstColor [[texture(2)]],
        texture2d<float, access::write> dstDepth [[texture(3)]],
        texture2d<float, access::read>  tileCoc  [[texture(4)]],
        constant DofPostUniforms &u [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        const uint width = srcColor.get_width();
        const uint height = srcColor.get_height();
        if (gid.x >= width || gid.y >= height) { return; }

        const float4 c0 = srcColor.read(gid);
        const float d0 = srcDepth.read(gid).r;
        // depth == 0 is "no cloud here" in the rasteriser's reverse-Z convention.
        const bool centreIsBackground = !(d0 > 0.0);

        // Local search radius: the widest splat that can reach this pixel, from
        // the dilated tile prepass. A global maxCocPx radius would make
        // small-CoC regions catastrophically noisy — with 32 taps spread over a
        // 24 px disc, a 4 px blur expects ~1 contributing tap, i.e. speckle.
        const float tileMax = tileCoc.read(gid / kDofTilePx).r;
        if (!(tileMax > 0.0)) {
            // Nothing anywhere near can scatter here.
            dstColor.write(c0, gid);
            if (centreIsBackground) { dstDepth.write(float4(0.0), gid); }
            return;
        }
        const float R = clamp(tileMax, 1.0, max(u.maxCocPx, 1.0));
        // The disc that must contain every splat of radius <= R: coverage ramps
        // to zero at R + 0.5, and the Monte-Carlo estimate is only unbiased if
        // the sampled extent and the area factor below agree.
        const float searchRadius = R + 0.5;

        const float zC = centreIsBackground ? kDofFarZ : dofPostViewZ(d0, u.invProjection);
        const float rC = centreIsBackground
            ? R
            : min(dofCocPixels(zC, u.apertureRadius, u.focusDistance, u.focalPx), R);
        if (!centreIsBackground && R <= 1.0 && rC < 0.5) {
            // Sharp pixel, nothing blurred within reach: pass through.
            dstColor.write(c0, gid);
            return;
        }

        // Per-pixel, per-frame jitter of the spiral (rotation + radial phase).
        // Residual undersampling then reads as noise the temporal accumulation
        // averages out, rather than as a fixed ring/spoke pattern.
        const float2 jitter = dofHash2(gid.y * width + gid.x, u.frameIndex);
        const float spiralRotation = jitter.x * 2.0 * M_PI_F;
        const float radialPhase = jitter.y;

        // Absolute energy, no normalisation. Taps spread uniformly over a zone
        // make each tap a Monte-Carlo sample of the incoming-energy integral over
        // that zone, so `e = w * zoneArea / zoneTaps` sums to an unbiased estimate
        // of the integral of w dA. The pi is the *sampled region's* area — always
        // pi, never areaFactor (areaFactor belongs to the splat shape, inside w).
        const uint taps = max(u.sampleCount, 1u);
        const float tapCount = float(taps);

        // Stratified two-zone sampling. R comes from the tile max, so it is the
        // CoC of the *widest* splat anywhere in the neighbourhood — a pixel whose
        // own blur is mild (rC ~ 1-3 px) sitting in a tile with R = 24 would have
        // its near field, where essentially all of its incoming energy lives,
        // sampled by only N * (rNear / searchRadius)^2 << 1 taps per frame. Split
        // the disc into an inner disc sized to the centre's own CoC and an outer
        // annulus, each with its own tap budget and its own area factor.
        const float innerWanted = clamp(2.0 * rC + 1.0, 1.5, searchRadius);
        const uint innerWantedTaps = min(max(taps / 2u, 8u), taps);
        // Degenerate case: a uniformly blurred region (and every background
        // centre, where rC = R) wants an inner disc that already is the whole
        // search disc. Collapse to a single zone with the full budget — bit for
        // bit the pre-stratification behaviour, which is correct there.
        const bool splitZones = (searchRadius - innerWanted >= 0.5) && (taps > innerWantedTaps);
        const float innerRadius = splitZones ? innerWanted : searchRadius;
        const uint innerTaps = splitZones ? innerWantedTaps : taps;
        const uint outerTaps = taps - innerTaps;
        const float innerR2 = innerRadius * innerRadius;
        const float outerR2 = searchRadius * searchRadius;
        const float innerEnergy = (M_PI_F * innerR2) / float(innerTaps);
        const float outerEnergy = (outerTaps > 0u)
            ? (M_PI_F * (outerR2 - innerR2)) / float(outerTaps)
            : 0.0;

        // The centre's own splat returns this fraction of its energy to itself:
        // all of it when in focus, ~1/area when blurred. It exactly replaces the
        // dist < 0.5 hole the tap loop skips, so no double counting. On a
        // background centre c0.a is 0 and the whole term vanishes.
        const float eSelf = min(1.0, 1.0 / (u.areaFactor * rC * rC + 1.0));
        float3 restRGB = eSelf * c0.a * c0.rgb;
        float restA = eSelf * c0.a;

        float3 fgRGB = float3(0.0);
        float fgA = 0.0;

        // A sharp centre occludes the blurred surface behind it: only let
        // background-classified taps through once the centre is itself
        // defocused enough to see past. Ramped, not switched, so pulling focus
        // doesn't pop.
        const float backgroundVisibility = centreIsBackground ? 1.0 : saturate(rC - 0.5);

        for (uint i = 0u; i < taps; ++i) {
            // Golden-angle spiral: sqrt-spaced inside the inner disc, spaced
            // uniformly in *area* across the outer annulus. The angle keeps
            // counting across the zone boundary (rather than restarting at the
            // zone's first index), so the outer taps never land on the inner
            // taps' spokes; only the radial mapping and the area factor differ.
            const bool inner = (i < innerTaps);
            const float zoneIndex = float(inner ? i : (i - innerTaps));
            const float zoneCount = float(inner ? innerTaps : outerTaps);
            const float t = (zoneIndex + radialPhase) / zoneCount;
            const float radius = inner
                ? (sqrt(t) * innerRadius)
                : sqrt(mix(innerR2, outerR2, t));
            const float angle = float(i) * kDofGoldenAngle + spiralRotation;
            const float2 offset = float2(cos(angle), sin(angle)) * radius;
            const int2 p = int2(gid) + int2(round(offset));
            if (p.x < 0 || p.y < 0 || p.x >= int(width) || p.y >= int(height)) { continue; }
            const float2 delta = float2(p - int2(gid));
            const float dist = length(delta);
            if (dist < 0.5) { continue; } // the centre is already in the sums

            const float dT = srcDepth.read(uint2(p)).r;
            if (!(dT > 0.0)) { continue; } // background tap: nothing to scatter
            const float zT = dofPostViewZ(dT, u.invProjection);
            const float rT = min(dofCocPixels(zT, u.apertureRadius, u.focusDistance, u.focalPx), R);

            // Scatter-as-gather: T contributes iff T's own splat covers C. The
            // aperture shape is applied along the direction from T to C, so a
            // bladed iris produces genuinely polygonal bokeh.
            const float shapeR = rT * dofPostApertureRadius(atan2(-delta.y, -delta.x), u.blades);
            const float coverage = saturate(shapeR + 0.5 - dist);
            if (coverage <= 0.0) { continue; }
            // Energy conservation: the splat spreads one point's light over its
            // whole area. The +1 keeps in-focus taps (area -> 0) finite.
            const float w = coverage / (u.areaFactor * rT * rT + 1.0);
            const float e = w * (inner ? innerEnergy : outerEnergy);

            const float4 cT = srcColor.read(uint2(p));
            if (zT < zC * (1.0 - kDofDepthEps)) {
                fgRGB += e * cT.a * cT.rgb;
                fgA += e * cT.a;
            } else {
                const bool isBackground = zT > zC * (1.0 + kDofDepthEps);
                const float er = isBackground ? e * backgroundVisibility : e;
                restRGB += er * cT.a * cT.rgb;
                restA += er * cT.a;
            }
        }

        // Both layers are already premultiplied absolute energy; only clamp the
        // (rare) overshoot past full opacity, then composite foreground-over-rest
        // (Porter-Duff, with the foreground's own alpha). No normalisation: a
        // pixel that only half-covers itself stays half-transparent, which is
        // exactly the silhouette fade the old ratio scheme destroyed.
        float4 fgLayer = float4(fgRGB, fgA);
        float4 restLayer = float4(restRGB, restA);
        if (fgLayer.w > 1.0) { fgLayer *= 1.0 / fgLayer.w; }
        if (restLayer.w > 1.0) { restLayer *= 1.0 / restLayer.w; }
        const float4 premultiplied = fgLayer + (1.0 - saturate(fgLayer.w)) * restLayer;

        const float alpha = saturate(premultiplied.w);
        // Straight (un-premultiplied) colour is what the rasteriser's resolve
        // writes and what the .alpha-blended composite expects. Where nothing
        // landed, keep the centre's colour so background pixels stay background.
        const float3 rgb = (alpha > 1e-4) ? (premultiplied.xyz / alpha) : c0.rgb;
        dstColor.write(float4(rgb, alpha), gid);

        // Silhouette growth: publish a depth for background pixels the bokeh
        // spills onto, or the library's depth-aware composite (which discards
        // depth-0 pixels) would clip the blur back to the sharp silhouette.
        //
        // This probe deliberately drops the per-frame jitter and uses a
        // frame-stable per-pixel rotation: the composite mask is binary, so a
        // stochastic mask would *flicker* frame to frame rather than converge,
        // whereas noisy colour is precisely what the accumulation pass averages
        // away. Dilated by 1.5 px so the mask is never tighter than the gather
        // that feeds it — over-permissive pixels simply carry alpha 0.
        if (centreIsBackground) {
            const float stableRotation = dofHash2(gid.y * width + gid.x, 0u).x * 2.0 * M_PI_F;
            float spillDepth = 0.0;
            for (uint i = 0u; i < taps; ++i) {
                const float radius = sqrt((float(i) + 0.5) / tapCount) * searchRadius;
                const float angle = float(i) * kDofGoldenAngle + stableRotation;
                const int2 p = int2(gid) + int2(round(float2(cos(angle), sin(angle)) * radius));
                if (p.x < 0 || p.y < 0 || p.x >= int(width) || p.y >= int(height)) { continue; }
                const float dT = srcDepth.read(uint2(p)).r;
                if (!(dT > 0.0)) { continue; }
                const float2 delta = float2(p - int2(gid));
                const float dist = length(delta);
                const float zT = dofPostViewZ(dT, u.invProjection);
                const float rT = min(dofCocPixels(zT, u.apertureRadius, u.focusDistance, u.focalPx), R);
                const float shapeR = rT * dofPostApertureRadius(atan2(-delta.y, -delta.x), u.blades);
                if (shapeR + 1.5 < dist) { continue; }
                spillDepth = max(spillDepth, dT); // reverse-Z: larger == nearer
            }
            dstDepth.write(float4(spillDepth), gid);
        }
    }
    """
}
#endif
