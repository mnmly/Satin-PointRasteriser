import Foundation
import Metal
import Satin
import SatinPointRasteriser
import SatinPointRasteriserStreaming
import simd
import SwiftPDAL
import Testing

// Env-gated streaming + render benchmark against a real COPC file. Skips
// unless `PR_BENCH_COPC` names a readable COPC LAZ file. Run in Release:
//
//   PR_BENCH_COPC=/path/to/file.copc.laz \
//     xcrun swift test -c release -Xswiftc -enable-testing --filter largeCloudRenderBench
//
// Optional knobs:
//   PR_BENCH_BUDGET_MB      streaming budget (default 4096)
//   PR_BENCH_SIZE           viewport as WxH (default 2560x1440)
//   PR_BENCH_SETTLE_S       per-pose settle timeout in seconds (default 90)
//   PR_BENCH_DECODE_QOS     "utility" to leave the decode workers at
//                           SwiftPDAL's default instead of user-initiated
//   PR_BENCH_UPLOAD_MB      StreamingAdapter.maxUploadBytesPerTick in MiB
//   PR_BENCH_UPLOAD_CHUNKS  StreamingAdapter.maxChunkUploadsPerTick
//   PR_BENCH_LOD_PER_FRAME  PointRasteriserConfiguration.lodPointsPerFrame
//                           (default 0 = full sweep; LOD-set route only)
//   PR_BENCH_POINT_PX       screen-space point diameter in pixels (default 5)
//   PR_BENCH_PASSES         set to print per-pass GPU time for each pose
//   PR_BENCH_LOD_SET        set to draw through an LOD set instead of directly
//
// For each scripted camera pose the bench streams until the source reports the
// view settled and residency has stopped moving (or the timeout hits), then
// reports how long the fill took, what is resident and drawn, the render-thread
// cost of the adapter's per-tick work, and GPU time per frame — both for a
// static frame (LOD select skipped) and for a frame that re-runs the select.
//
// Disk and decode timings vary a lot between runs; compare interleaved runs,
// not a single before/after pair.

private struct PoseResult {
    let name: String
    let settleSeconds: Double
    /// Seconds until the resident point count last changed.
    let fillSeconds: Double
    let settled: Bool
    let budgetLimited: Bool
    let residentChunks: Int
    let residentPoints: Int
    let residentSlots: Int
    let lodCount: Int
    let starvedTicks: Int
    let maxPumpMS: Double
    let meanPumpMS: Double
    let gpuStaticMedianMS: Double
    let gpuSelectMedianMS: Double
    let cpuEncodeMedianMS: Double
}

private func percentile(_ values: [Double], _ p: Double) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, max(0, Int((Double(sorted.count) * p).rounded(.down))))]
}

private func milliseconds(_ duration: Duration) -> Double {
    let c = duration.components
    return Double(c.seconds) * 1e3 + Double(c.attoseconds) * 1e-15
}

@Test func largeCloudRenderBench() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let path = env["PR_BENCH_COPC"], !path.isEmpty else {
        print("[SKIP] largeCloudRenderBench: set PR_BENCH_COPC to a COPC path to run this bench.")
        return
    }
    let url = URL(fileURLWithPath: path)
    guard FileManager.default.fileExists(atPath: url.path) else {
        Issue.record("PR_BENCH_COPC points to a missing file: \(url.path)")
        return
    }
    let budgetBytes = (env["PR_BENCH_BUDGET_MB"].flatMap(Int.init) ?? 4096) * 1024 * 1024
    let settleTimeout = env["PR_BENCH_SETTLE_S"].flatMap(Double.init) ?? 90
    var width = 2560
    var height = 1440
    if let size = env["PR_BENCH_SIZE"]?.split(separator: "x").compactMap({ Int($0) }), size.count == 2 {
        width = size[0]
        height = size[1]
    }

    let device = try #require(MTLCreateSystemDefaultDevice(), "bench requires a Metal device")
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)

    // The example's streaming options.
    let cores = max(2, ProcessInfo.processInfo.activeProcessorCount)
    let options = StreamingOptions(
        maxInFlightLoads: cores * 16,
        decodeConcurrency: cores,
        driverTickInterval: .milliseconds(16),
        residencyPolicy: .frustumFirstThenHalo,
        alwaysResidentDepth: 2
    )
    let openClock = ContinuousClock.now
    let source = try await CopcStreamingPointCloudSource.open(url, options: options)
    let openMS = milliseconds(ContinuousClock.now - openClock)
    if env["PR_BENCH_DECODE_QOS"] != "utility" { source.setDecodeWorkerPriority(.userInitiated) }
    source.setBudget(budgetBytes)

    let cloud = StreamingAdapter.makeCloud(
        context: context, source: source.info, budgetBytes: budgetBytes,
        rasterisesDirectly: env["PR_BENCH_LOD_SET"] == nil, label: "Bench"
    )
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    adapter.coarsePinnedDepth = 2
    if let megabytes = env["PR_BENCH_UPLOAD_MB"].flatMap(Int.init) { adapter.maxUploadBytesPerTick = megabytes * 1024 * 1024 }
    if let chunks = env["PR_BENCH_UPLOAD_CHUNKS"].flatMap(Int.init) { adapter.maxChunkUploadsPerTick = chunks }

    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.configuration.lodPointsPerFrame = env["PR_BENCH_LOD_PER_FRAME"].flatMap(Int.init) ?? 0
    if let pixels = env["PR_BENCH_POINT_PX"].flatMap(Float.init) {
        rasteriser.configuration.pointSizing = .screenSpace(pixels: pixels)
    }
    let printPasses = env["PR_BENCH_PASSES"] != nil
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(width), Float(height)), scaleFactor: 1)
    let viewport = simd_float4(0, 0, Float(width), Float(height))
    let viewportSize = SIMD2<Float>(Float(width), Float(height))

    let shift = SIMD3<Float>(source.info.originShift)
    let bmin = source.info.bounds.min - shift
    let bmax = source.info.bounds.max - shift
    let center = (bmin + bmax) * 0.5
    let radius = max(simd_length(bmax - bmin) * 0.5, 0.01)

    let camera = PerspectiveCamera(context: context, position: .zero, near: 0.01, far: 1000, fov: 45)
    camera.aspect = Float(width) / Float(height)

    func place(position: SIMD3<Float>, target: SIMD3<Float>) {
        let d = max(simd_length(position - target), 0.01)
        camera.near = max(d - radius * 3, radius * 0.0005)
        camera.far = d + radius * 4
        camera.position = position
        camera.lookAt(target: target)
    }

    /// Render one frame; returns (gpu ms, cpu encode ms).
    func renderFrame() throws -> (Double, Double) {
        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else { return (0, 0) }
        let start = ContinuousClock.now
        rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
        try rasteriser.encode(commandBuffer)
        let cpu = milliseconds(ContinuousClock.now - start)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return ((commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1e3, cpu)
    }

    func runPose(_ name: String, position: SIMD3<Float>, target: SIMD3<Float>) async throws -> PoseResult {
        place(position: position, target: target)
        let starvedBefore = adapter.starvedTickCount
        var pumpTimes: [Double] = []
        let start = ContinuousClock.now
        var settled = false
        var stableTicks = 0
        var lastResidentPoints = -1
        var fillSeconds = 0.0
        while milliseconds(ContinuousClock.now - start) < settleTimeout * 1e3 {
            let tickStart = ContinuousClock.now
            adapter.update(camera: camera, viewport: viewportSize)
            pumpTimes.append(milliseconds(ContinuousClock.now - tickStart))
            _ = try renderFrame()
            let residencyChanged = adapter.residentPoints != lastResidentPoints
            if residencyChanged {
                lastResidentPoints = adapter.residentPoints
                fillSeconds = milliseconds(ContinuousClock.now - start) / 1e3
            }
            // "Settled" only says everything wanted has arrived; chunks the new
            // view no longer wants leave a few driver ticks later. Wait until
            // residency has also stopped moving for about a second.
            if !residencyChanged, source.isResidencySettled, adapter.pendingUploadCount == 0 {
                stableTicks += 1
                if stableTicks >= 60 { settled = true; break }
            } else {
                stableTicks = 0
            }
            try? await Task.sleep(for: .milliseconds(8))
        }
        let settleSeconds = milliseconds(ContinuousClock.now - start) / 1e3
        if !settled {
            print("  unsettled[\(name)]: \(adapter.telemetry.state) pending=\(adapter.pendingUploadCount) free=\(cloud.freeSlotCount) reclaiming=\(cloud.reclaimingSlotCount) notices=\(adapter.notices)")
        }

        var gpuStatic: [Double] = []
        var cpu: [Double] = []
        for _ in 0 ..< 8 { _ = try renderFrame() }
        for _ in 0 ..< 60 {
            let (g, c) = try renderFrame()
            gpuStatic.append(g)
            cpu.append(c)
        }
        // A camera nudge too small to see invalidates the select key, so these
        // frames pay for a full LOD select as a moving camera would.
        var gpuSelect: [Double] = []
        for frame in 0 ..< 30 {
            camera.position = position + SIMD3<Float>(radius * 1e-6 * Float(frame % 2 == 0 ? 1 : -1), 0, 0)
            camera.lookAt(target: target)
            gpuSelect.append(try renderFrame().0)
        }
        place(position: position, target: target)
        if printPasses {
            // Timings lag the encoded frame, so render a few of each kind.
            rasteriser.isPassTimingEnabled = true
            for _ in 0 ..< 4 { _ = try renderFrame() }
            let staticPasses = rasteriser.lastPassTimings
            for frame in 0 ..< 4 {
                camera.position = position + SIMD3<Float>(radius * 1e-6 * Float(frame % 2 == 0 ? 1 : -1), 0, 0)
                camera.lookAt(target: target)
                _ = try renderFrame()
            }
            let selectPasses = rasteriser.lastPassTimings
            rasteriser.isPassTimingEnabled = false
            place(position: position, target: target)
            let describe: ([PassTimings]) -> String = { $0.map { "\($0.label)=\(String(format: "%.2f", $0.gpuMilliseconds))" }.joined(separator: " ") }
            print("  passes[\(name)] static: \(describe(staticPasses))")
            print("  passes[\(name)] select: \(describe(selectPasses))")
        }
        return PoseResult(
            name: name,
            settleSeconds: settleSeconds,
            fillSeconds: fillSeconds,
            settled: settled,
            budgetLimited: adapter.residencyBudgetLimited,
            residentChunks: adapter.residentChunks,
            residentPoints: adapter.residentPoints,
            residentSlots: cloud.residentBatchCount,
            lodCount: cloud.lodCount,
            starvedTicks: adapter.starvedTickCount - starvedBefore,
            maxPumpMS: pumpTimes.max() ?? 0,
            meanPumpMS: pumpTimes.isEmpty ? 0 : pumpTimes.reduce(0, +) / Double(pumpTimes.count),
            gpuStaticMedianMS: percentile(gpuStatic, 0.5),
            gpuSelectMedianMS: percentile(gpuSelect, 0.5),
            cpuEncodeMedianMS: percentile(cpu, 0.5)
        )
    }

    // Pipelines compile lazily on first use; absorb that before timing.
    place(position: center + SIMD3<Float>(0, 0, radius * 4), target: center)
    for _ in 0 ..< 4 { _ = try renderFrame() }

    let fov = camera.fov * 0.5 * .pi / 180
    let farDistance = radius / max(tanf(fov), 0.001) * 1.35
    var results: [PoseResult] = []
    // Whole-bounds framing — the pose the example opens on.
    results.append(try await runPose("far", position: center + SIMD3<Float>(0, 0, farDistance), target: center))
    // Oblique three-quarter view at roughly one radius.
    results.append(try await runPose(
        "oblique",
        position: center + simd_normalize(SIMD3<Float>(1, -1, 0.7)) * radius * 1.1,
        target: center
    ))
    // Mid zoom toward the centre.
    results.append(try await runPose("mid", position: center + SIMD3<Float>(0, 0, farDistance * 0.25), target: center))
    // Close-up inside the cloud, looking across it.
    results.append(try await runPose(
        "near",
        position: center + SIMD3<Float>(0, -radius * 0.04, radius * 0.02),
        target: center + SIMD3<Float>(0, radius * 0.1, 0)
    ))
    // Back out: exercises eviction + re-admission of the coarse shell.
    results.append(try await runPose("far-again", position: center + SIMD3<Float>(0, 0, farDistance), target: center))

    let stats = source.decodeStats()
    let telemetry = adapter.telemetry
    adapter.close()

    let info = source.info
    print("=== Large-cloud render bench (PointRasteriser) ===")
    print("file: \(url.lastPathComponent)  totalPoints=\(info.totalPoints)  maxDepth=\(info.maxDepth)  pool=\(cloud.batchCount) slots x \(info.pointsPerBatch) pts  lodCapacity=\(cloud.lodCapacity)  direct=\(cloud.rasterisesDirectly)")
    print("viewport: \(width)x\(height)  budget=\(budgetBytes / 1024 / 1024) MB  open=\(String(format: "%.0f", openMS)) ms  upload/tick=\(adapter.maxUploadBytesPerTick / 1024) KiB, \(adapter.maxChunkUploadsPerTick) chunks  lodPointsPerFrame=\(rasteriser.configuration.lodPointsPerFrame)")
    print("decoded total: chunks=\(stats.decodedChunks) points=\(stats.decodedPoints)  uploaded=\(telemetry.totalChunksUploaded) evicted=\(telemetry.totalChunksEvicted) droppedPending=\(telemetry.totalPendingDroppedByEviction)")
    print("pose       settle(s) fill(s) ok lim  chunks    resident   slots    lodCount starved pump-max pump-mean gpu-static gpu-select cpu-enc")
    for r in results {
        print(String(
            format: "%@ %8.2f %7.2f  %@   %@ %7d %11d %7d %11d %7d %8.2f %9.3f %10.2f %10.2f %7.3f",
            r.name.padding(toLength: 10, withPad: " ", startingAt: 0) as NSString,
            r.settleSeconds, r.fillSeconds,
            (r.settled ? "Y" : "n") as NSString, (r.budgetLimited ? "Y" : "-") as NSString,
            r.residentChunks, r.residentPoints, r.residentSlots, r.lodCount, r.starvedTicks,
            r.maxPumpMS, r.meanPumpMS, r.gpuStaticMedianMS, r.gpuSelectMedianMS, r.cpuEncodeMedianMS
        ))
    }

    #expect(results.allSatisfy { $0.residentPoints > 0 }, "a pose rendered with nothing resident")
}
