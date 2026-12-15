import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinPointRasteriser

// Per-pass GPU timing (`PointRasteriser.isPassTimingEnabled`): the counter
// sample buffers must actually resolve, name the passes the encode flow
// creates, and report plausible non-zero times. On a GPU-less CI host
// `MTLCreateSystemDefaultDevice()` returns nil and the tests return early.

/// Drives `frames` offscreen frames on one rasteriser, returning the pass
/// timings published after each completed command buffer.
private func renderTimedFrames(
    device: MTLDevice,
    frames: Int,
    width: Int = 256,
    height: Int = 256,
    configure: (PointRasteriser) -> Void = { _ in }
) throws -> (rasteriser: PointRasteriser, perFrame: [[PassTimings]])? {
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.configuration.enableCLOD = false
    configure(rasteriser)

    let cloud = PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 24))
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(width), Float(height)), scaleFactor: 1)

    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 100, fov: 45)
    camera.aspect = Float(width) / Float(height)
    camera.lookAt(target: .zero)
    let viewport = simd_float4(0, 0, Float(width), Float(height))

    var perFrame: [[PassTimings]] = []
    for frame in 0 ..< frames {
        // Jitter the camera so the full-sweep LODSelect skip key never matches
        // and the LOD passes run every frame.
        camera.position = SIMD3<Float>(Float(frame) * 1e-4, 0, 2.4)
        camera.lookAt(target: .zero)
        rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else { return nil }
        try rasteriser.encode(commandBuffer)
        commandBuffer.commit()
        // Metal invokes completion handlers before this returns, so the timings
        // for this command buffer are published by the time we read them.
        commandBuffer.waitUntilCompleted()
        perFrame.append(rasteriser.lastPassTimings)
    }
    return (rasteriser, perFrame)
}

@Test func passTimingIsOffByDefaultAndPublishesNothing() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    guard let run = try renderTimedFrames(device: device, frames: 2) else {
        Issue.record("failed to render"); return
    }
    #expect(run.rasteriser.isPassTimingEnabled == false)
    #expect(run.rasteriser.lastPassTimings.isEmpty)
    #expect(run.perFrame.allSatisfy { $0.isEmpty })
}

@Test func passTimingReportsEveryHighQualityPassWithPlausibleTimes() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    guard device.supportsCounterSampling(.atStageBoundary) else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    guard let run = try renderTimedFrames(device: device, frames: 4, configure: { $0.isPassTimingEnabled = true }) else {
        Issue.record("failed to render"); return
    }
    #expect(run.rasteriser.isPassTimingEnabled)
    #expect(run.rasteriser.diagnostics.isEmpty, "unexpected diagnostics: \(run.rasteriser.diagnostics)")

    // Timings land on command-buffer completion, so the *first* frame already
    // has them here (we wait), but assert on the steady state to keep the test
    // honest about the documented one-frame latency.
    let timed = run.perFrame.dropFirst()
    #expect(timed.allSatisfy { !$0.isEmpty }, "no pass timings published")

    for frame in timed {
        let labels = frame.map(\.label)
        // The .highQualityAverage encode flow, in order.
        #expect(labels == ["LODReset", "LODSelect", "LODFinalize", "Clear", "Depth", "Color", "Resolve"],
                "unexpected pass list: \(labels)")
        for pass in frame {
            #expect(pass.gpuMilliseconds > 0, "\(pass.label) reported \(pass.gpuMilliseconds) ms")
            // A 24³ cloud at 256×256 is microseconds of work; anything near a
            // second means the tick→ns correlation is wrong, not that the GPU
            // is slow.
            #expect(pass.gpuMilliseconds < 100, "\(pass.label) reported \(pass.gpuMilliseconds) ms")
        }
    }
}

@Test func passTimingCoversHoleFillIterationsAndSumsUnderTheFrame() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    guard device.supportsCounterSampling(.atStageBoundary) else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    guard let run = try renderTimedFrames(device: device, frames: 3, configure: { rasteriser in
        rasteriser.isPassTimingEnabled = true
        rasteriser.configuration.holeFillIterations = 2
    }) else {
        Issue.record("failed to render"); return
    }

    guard let frame = run.perFrame.last, !frame.isEmpty else {
        Issue.record("no pass timings published"); return
    }
    #expect(frame.filter { $0.label == "HoleFill" }.count == 2,
            "expected one entry per hole-fill iteration, got \(frame.map(\.label))")
}

@Test func passTimingCoversTheNearestPointFlow() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    guard device.supportsCounterSampling(.atStageBoundary) else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    guard let run = try renderTimedFrames(device: device, frames: 3, configure: { rasteriser in
        rasteriser.isPassTimingEnabled = true
        rasteriser.configuration.renderMode = .nearestPoint
    }) else {
        Issue.record("failed to render"); return
    }

    guard let frame = run.perFrame.last, !frame.isEmpty else {
        Issue.record("no pass timings published"); return
    }
    let labels = Set(frame.map(\.label))
    #expect(labels.contains("NearestReset"))
    #expect(labels.contains("NearestResolve"))
    // Either the Apple9 64-bit winner+split fast path or the portable two-pass
    // fallback, depending on the device.
    #expect(labels.contains("NearestWinner64") || labels.contains("NearestDepth"),
            "unexpected nearest pass list: \(frame.map(\.label))")
    #expect(frame.allSatisfy { $0.gpuMilliseconds > 0 })
}
