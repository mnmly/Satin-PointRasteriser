import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinPointRasteriser

// The diagnostics channel: the rasteriser's only signal for setup problems that
// otherwise render as a black screen or a dead knob (kernel-name mismatch,
// shader compile failure, mistyped uniform, encode-before-update). The contract
// these tests pin down is "a clean frame leaves `diagnostics` empty".

/// Collects diagnostics from a sink/callback. A reference type so the escaping
/// closure and the assertions see the same storage.
private final class DiagnosticCollector {
    private(set) var recorded: [PointRasteriserDiagnostic] = []
    func append(_ diagnostic: PointRasteriserDiagnostic) { recorded.append(diagnostic) }
}

/// Deliberately misnamed: Satin derives the kernel from the class name, so this
/// looks for `lodClearUpdate` in a shader file that declares `clearUpdate`.
private final class LodClearProcessor: BasePointRasteriserProcessor {}

/// One offscreen frame driven exactly the way a host drives it, so the happy
/// path can assert an empty diagnostics list.
private func makeRasteriser(device: MTLDevice, size: Int = 128) -> (PointRasteriser, Context, PerspectiveCamera) {
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.configuration.pointSizing = .screenSpace(pixels: 6)
    let cloud = PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 8))
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(size), Float(size)), scaleFactor: 1)
    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 100, fov: 45)
    camera.aspect = 1
    camera.lookAt(target: .zero)
    return (rasteriser, context, camera)
}

@Test func wrongKernelNameReportsOneDiagnosticNamingTheKernel() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    // A real, compilable shader file — only the kernel name is wrong.
    let pipelineURL = PointRasteriserResources.pipelinesURL
        .appendingPathComponent("Clear")
        .appendingPathComponent("Shaders.metal")
    let processor = LodClearProcessor(device: device, pipelineURL: pipelineURL, live: false)
    #expect(processor.updatePipeline == nil, "expected the misnamed kernel to fail pipeline creation")

    let collector = DiagnosticCollector()
    processor.diagnosticSink = { collector.append($0) }

    guard let queue = device.makeCommandQueue(), let commandBuffer = queue.makeCommandBuffer() else {
        Issue.record("failed to make a command queue/buffer")
        return
    }
    // Asked to encode twice: the processor must report exactly once.
    try processor.encodeIfReady(commandBuffer, isReady: true)
    try processor.encodeIfReady(commandBuffer, isReady: true)

    #expect(collector.recorded.count == 1, "expected one diagnostic, got \(collector.recorded.map(\.description))")
    guard let diagnostic = collector.recorded.first else { return }
    #expect(diagnostic.severity == .error)
    #expect(diagnostic.pass == "LodClear")
    #expect(diagnostic.message.contains("lodClearUpdate"), "message should name the expected kernel: \(diagnostic.message)")
}

@Test func processorFailuresReachTheRasteriserChannel() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    // Sabotage the pipeline directory so every pass fails to compile, proving
    // the sink PointRasteriser injects into its processors is actually wired up.
    let realPipelinesURL = PointRasteriserResources.pipelinesURL
    PointRasteriserResources.pipelinesURL = URL(fileURLWithPath: "/nonexistent/PointRasteriserPipelines")
    defer { PointRasteriserResources.pipelinesURL = realPipelinesURL }

    let (rasteriser, context, camera) = makeRasteriser(device: device)
    rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, 128, 128), index: 0)
    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    try rasteriser.encode(commandBuffer)
    try rasteriser.encode(commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    let passes = Set(rasteriser.diagnostics.map(\.pass))
    #expect(rasteriser.diagnostics.allSatisfy { $0.severity == .error })
    #expect(passes.contains("LODSelect"), "expected a LODSelect diagnostic, got \(passes)")
    #expect(passes.contains("DepthPass"), "expected a DepthPass diagnostic, got \(passes)")
    // One entry per pass even though we encoded twice.
    #expect(rasteriser.diagnostics.count == passes.count)
    // The kernel name is Satin's acronym-lowercased derivation, not `lodSelectUpdate`.
    #expect(rasteriser.diagnostics.contains { $0.message.contains("lodselectUpdate") })
}

@Test func mistypedUniformsAreReportedAgainstTheKernelsParameters() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    // Correctly named processor → the pipeline compiles; only the uniform
    // pushes below are wrong.
    let processor = ClearProcessor(device: device, pipelinesURL: PointRasteriserResources.pipelinesURL, live: false)
    #expect(processor.updatePipeline != nil, "Clear kernel should compile")

    let collector = DiagnosticCollector()
    processor.diagnosticSink = { collector.append($0) }
    processor.set("pixelCoount", 4)         // typo: no such member
    processor.set("pixelCount", Float(4))   // right name, wrong type

    guard let queue = device.makeCommandQueue(), let commandBuffer = queue.makeCommandBuffer() else {
        Issue.record("failed to make a command queue/buffer")
        return
    }
    try processor.encodeIfReady(commandBuffer, isReady: false)
    try processor.encodeIfReady(commandBuffer, isReady: false)

    let messages = collector.recorded.map(\.message)
    #expect(collector.recorded.count == 2, "expected two uniform diagnostics, got \(messages)")
    #expect(collector.recorded.allSatisfy { $0.severity == .error && $0.pass == "Clear" })
    #expect(messages.contains { $0.contains("`pixelCoount`") && $0.contains("no such member") })
    #expect(messages.contains { $0.contains("`pixelCount`") && $0.contains("FloatParameter") })
}

@Test func encodeWithoutUpdateReportsOnce() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, _) = makeRasteriser(device: device)
    let collector = DiagnosticCollector()
    rasteriser.onDiagnostic = { collector.append($0) }

    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    try rasteriser.encode(commandBuffer)
    try rasteriser.encode(commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    let missingUpdate = rasteriser.diagnostics.filter { $0.message.contains("before update") }
    #expect(missingUpdate.count == 1, "expected one encode-without-update diagnostic, got \(rasteriser.diagnostics.map(\.description))")
    #expect(missingUpdate.first?.severity == .error)
    #expect(collector.recorded.filter { $0.message.contains("before update") }.count == 1)
}

@Test func updateThenRepeatedEncodesReportNothing() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, camera) = makeRasteriser(device: device)
    let viewport = simd_float4(0, 0, 128, 128)
    rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)

    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    try rasteriser.encode(commandBuffer)
    #expect(rasteriser.diagnostics.isEmpty, "first encode after update: \(rasteriser.diagnostics.map(\.description))")

    // A second encode on the same update is legitimate (the bench does it).
    try rasteriser.encode(commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    #expect(rasteriser.diagnostics.isEmpty, "second encode after one update: \(rasteriser.diagnostics.map(\.description))")
}

@Test func repeatedIdenticalFailuresAreDeduplicated() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, _, _) = makeRasteriser(device: device)
    let collector = DiagnosticCollector()
    rasteriser.onDiagnostic = { collector.append($0) }

    rasteriser.reportDiagnostic(.error, pass: "DepthPass", "same failure")
    rasteriser.reportDiagnostic(.error, pass: "DepthPass", "same failure")
    // Same message, different pass/severity → genuinely different diagnostics.
    rasteriser.reportDiagnostic(.warning, pass: "DepthPass", "same failure")
    rasteriser.reportDiagnostic(.error, pass: "ColorPass", "same failure")

    #expect(rasteriser.diagnostics.count == 3)
    #expect(collector.recorded.count == 3, "onDiagnostic must fire once per unique diagnostic")
    #expect(rasteriser.diagnostics.first?.description == "[DepthPass] same failure")
}

@Test func happyPathRenderLeavesNoDiagnostics() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, camera) = makeRasteriser(device: device)
    let collector = DiagnosticCollector()
    rasteriser.onDiagnostic = { collector.append($0) }
    let viewport = simd_float4(0, 0, 128, 128)

    for _ in 0 ..< 3 {
        rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
            Issue.record("failed to make a command buffer")
            return
        }
        try rasteriser.encode(commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    #expect(rasteriser.outputTexture != nil)
    #expect(rasteriser.diagnostics.isEmpty, "clean render reported: \(rasteriser.diagnostics.map(\.description))")
    #expect(collector.recorded.isEmpty)
}

@Test func lodCapacityOverflowArrivesAsAWarning() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.configuration.pointSizing = .screenSpace(pixels: 5)
    let packed = PointCloudFixtures.cubeGrid(pointsPerAxis: 16)
    let cloud = PointRasteriserPointCloud(context: context, packed: packed, lodCapacity: 64)
    cloud.label = "TinyCapacityCloud"
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (128, 128), scaleFactor: 1)
    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 100, fov: 45)
    camera.aspect = 1
    camera.lookAt(target: .zero)

    // The warning reads the *front* (last completed) sweep's drained stats, so it
    // lands on the frame after the one that overflowed.
    for _ in 0 ..< 2 {
        rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, 128, 128), index: 0)
        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
            Issue.record("failed to make a command buffer")
            return
        }
        try rasteriser.encode(commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    #expect(cloud.lodOverflowed, "fixture should overflow a 64-point capacity")
    let overflow = rasteriser.diagnostics.filter { $0.message.contains("LOD capacity exceeded") }
    #expect(overflow.count == 1, "expected one overflow warning, got \(rasteriser.diagnostics.map(\.description))")
    #expect(overflow.first?.severity == .warning)
    #expect(overflow.first?.pass == "TinyCapacityCloud")
}

// MARK: - Sketch passes (DisplacementPass / TintPass)

/// A displacement kernel that compiles and does something harmless.
private let validDisplacementKernel = """
kernel void computeDisplacement(uint id [[thread_position_in_grid]], SCR_DISPLACEMENT_KERNEL_BUFFERS) {
    RasterBatch batch; uint pointIndex; uint localOffset;
    if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
    displacements[pointIndex] = float3(0.0, 0.1, 0.0);
}
"""

private let validTintKernel = """
kernel void computeTint(uint id [[thread_position_in_grid]], SCR_TINT_KERNEL_BUFFERS) {
    RasterBatch batch; uint pointIndex; uint localOffset;
    if (!scr_resolveTintThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
    tints[pointIndex] = float4(1.0, 0.0, 0.0, 1.0);
}
"""

/// Write a sketch kernel to a temp file (overwriting `at:` when given, which is
/// how the live-reload cycle is simulated) and return its URL.
@discardableResult
private func writeSketchKernel(_ source: String, name: String = "diag", at url: URL? = nil) -> URL {
    let target = url ?? FileManager.default.temporaryDirectory
        .appendingPathComponent("\(name)-\(UUID().uuidString).metal")
    try! source.write(to: target, atomically: true, encoding: .utf8)
    return target
}

@Test func displacementPassWithWrongKernelNameIsNotReadyAndReportsOnce() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, _) = makeRasteriser(device: device)
    // A file that compiles fine — only the kernel we ask for doesn't exist.
    let url = writeSketchKernel(validDisplacementKernel, name: "disp-valid-source")
    let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, kernelName: "computeDisplacementt", live: false)

    #expect(!pass.isReady, "a missing kernel must leave the pass not ready")
    guard case let .kernelNotFound(name, file)? = pass.lastError else {
        Issue.record("expected .kernelNotFound, got \(String(describing: pass.lastError))")
        return
    }
    #expect(name == "computeDisplacementt")
    #expect(file == url.lastPathComponent)

    // Encoding a dead pass must not spam: the build-time report already covers it.
    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    pass.encode(commandBuffer: commandBuffer)
    pass.encode(commandBuffer: commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    let reported = rasteriser.diagnostics.filter { $0.pass == "DisplacementPass" }
    #expect(reported.count == 1, "expected one DisplacementPass diagnostic, got \(rasteriser.diagnostics.map(\.description))")
    #expect(reported.first?.severity == .error)
    // Several passes share the "DisplacementPass" tag, so the message must
    // identify *which* instance failed.
    #expect(reported.first?.message.contains("computeDisplacementt") == true)
    #expect(reported.first?.message.contains(url.lastPathComponent) == true)
    // A dead displacement pass must not have claimed the displacement slot.
    #expect(!rasteriser.isDisplacementActive)
}

@Test func tintPassWithBrokenSourceReportsCompilationFailure() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, _, _) = makeRasteriser(device: device)
    let url = writeSketchKernel("kernel void computeTint(uint id [[thread_position_in_grid]]) { this is not MSL }", name: "tint-broken")
    let pass = TintPass(rasteriser: rasteriser, kernelURL: url, live: false)

    #expect(!pass.isReady)
    guard case .compilationFailed? = pass.lastError else {
        Issue.record("expected .compilationFailed, got \(String(describing: pass.lastError))")
        return
    }
    let reported = rasteriser.diagnostics.filter { $0.pass == "TintPass" }
    #expect(reported.count == 1, "expected one TintPass diagnostic, got \(rasteriser.diagnostics.map(\.description))")
    #expect(reported.first?.message.contains(url.lastPathComponent) == true)
}

@Test func passWithMissingKernelFileReportsUnreadableSource() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, _, _) = makeRasteriser(device: device)
    let url = URL(fileURLWithPath: "/nonexistent/Sketch/Displace.metal")
    let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, live: false)

    #expect(!pass.isReady)
    guard case .sourceUnavailable? = pass.lastError else {
        Issue.record("expected .sourceUnavailable, got \(String(describing: pass.lastError))")
        return
    }
    #expect(rasteriser.diagnostics.count == 1)
    #expect(rasteriser.diagnostics.first?.message.contains(url.path) == true)
}

@Test func healthySketchPassesAreReadyAndSilent() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, camera) = makeRasteriser(device: device)
    let displacement = DisplacementPass(rasteriser: rasteriser, kernelURL: writeSketchKernel(validDisplacementKernel, name: "disp-ok"), live: false)
    let tint = TintPass(rasteriser: rasteriser, kernelURL: writeSketchKernel(validTintKernel, name: "tint-ok"), live: false)

    #expect(displacement.isReady)
    #expect(displacement.lastError == nil)
    #expect(tint.isReady)
    #expect(tint.lastError == nil)

    rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, 128, 128), index: 0)
    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    displacement.encode(commandBuffer: commandBuffer)
    tint.encode(commandBuffer: commandBuffer)
    try rasteriser.encode(commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    #expect(rasteriser.diagnostics.isEmpty, "working passes reported: \(rasteriser.diagnostics.map(\.description))")
    #expect(displacement.isReady)
    #expect(tint.isReady)
}

/// The live-reload cycle a sketch author actually lives through: working kernel →
/// broken edit → fixed edit → a *different* breakage. Driven through
/// `rebuildPipeline()` rather than the `MetalFileCompiler` watcher, whose 0.25 s
/// poll + main-queue delivery can't be pumped deterministically from a test.
@Test func liveReloadFailureSetsThenClearsLastError() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, _, _) = makeRasteriser(device: device)
    let url = writeSketchKernel(validDisplacementKernel, name: "disp-reload")
    let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, live: false)
    #expect(pass.isReady, "first build should succeed: \(String(describing: pass.lastError))")
    #expect(rasteriser.diagnostics.isEmpty)

    // Broken edit: the pipeline stays (last good kernel keeps running), but the
    // pass reports that the edit didn't take.
    writeSketchKernel(validDisplacementKernel + "\nthis is not MSL\n", at: url)
    pass.rebuildPipeline()
    #expect(!pass.isReady)
    guard case .compilationFailed? = pass.lastError else {
        Issue.record("expected .compilationFailed, got \(String(describing: pass.lastError))")
        return
    }
    #expect(rasteriser.diagnostics.count == 1)

    // Fixed edit: error cleared, ready again.
    writeSketchKernel(validDisplacementKernel, at: url)
    pass.rebuildPipeline()
    #expect(pass.isReady, "a successful reload must clear lastError, got \(String(describing: pass.lastError))")
    #expect(pass.lastError == nil)
    #expect(rasteriser.diagnostics.count == 1, "a successful reload must not add a diagnostic")

    // A *second, different* failure must survive dedup (same pass, new message).
    writeSketchKernel(validDisplacementKernel.replacingOccurrences(of: "computeDisplacement", with: "computeSomethingElse"), at: url)
    pass.rebuildPipeline()
    #expect(!pass.isReady)
    guard case .kernelNotFound? = pass.lastError else {
        Issue.record("expected .kernelNotFound, got \(String(describing: pass.lastError))")
        return
    }
    #expect(rasteriser.diagnostics.count == 2, "a different second failure must not be deduped away: \(rasteriser.diagnostics.map(\.description))")

    // And back to healthy.
    writeSketchKernel(validDisplacementKernel, at: url)
    pass.rebuildPipeline()
    #expect(pass.isReady)
    #expect(rasteriser.diagnostics.count == 2)
}

@Test func nearestModeRenderLeavesNoDiagnostics() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let (rasteriser, context, camera) = makeRasteriser(device: device)
    rasteriser.configuration.renderMode = .nearestPoint
    let viewport = simd_float4(0, 0, 128, 128)
    rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)

    guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
        Issue.record("failed to make a command buffer")
        return
    }
    try rasteriser.encode(commandBuffer)
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    #expect(rasteriser.diagnostics.isEmpty, "nearest-mode render reported: \(rasteriser.diagnostics.map(\.description))")
}
