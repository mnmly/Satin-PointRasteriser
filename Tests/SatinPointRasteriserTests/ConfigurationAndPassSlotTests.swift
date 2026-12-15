import Foundation
import Metal
import Satin
import Testing
@testable import SatinPointRasteriser

// Wave-2 (0.2.0) contracts: the `PointSizing` enum replacing the four point-size
// fields, `PointRasteriserConfiguration.validate()`, per-pass effect activation
// replacing the rasteriser-global apply flags, and the byte-identity of the
// sketch preambles across the shared-core refactor.

// MARK: - PointSizing → shader uniforms

@Test func screenSpaceSizingIsTheOnScreenDiameterAndHasNoPixelBand() {
    // The screen-space branch of `pointFootprintRadius` uses only the scale, so
    // the case carries only `pixels` — the band it derives is inert filler that
    // must never override the requested diameter.
    let u = PointSizing.screenSpace(pixels: 7).uniforms
    #expect(u.mode == .screenSpace)
    #expect(u.scale == 7)
    #expect(u.minimumPixels == 1)
    #expect(u.maximumPixels == 7, "the inert upper filler must not clamp the requested diameter")
}

@Test func worldSpaceSizingCarriesRadiusAndClampBand() {
    let u = PointSizing.worldSpace(radius: 0.02, minimumPixels: 2, maximumPixels: 24).uniforms
    #expect(u.mode == .worldSpace)
    #expect(u.scale == 0.02)
    #expect(u.minimumPixels == 2)
    #expect(u.maximumPixels == 24)

    // Defaults match the pre-0.2.0 minimumPointSize / maximumPointSize defaults.
    let defaults = PointSizing.worldSpace(radius: 0.02).uniforms
    #expect(defaults.minimumPixels == 1 && defaults.maximumPixels == 5)
}

@Test func defaultConfigurationSizingMatchesPre020Defaults() {
    // screenSpace(pixels: 5) must resolve to exactly the old
    // (mode .screenSpace, scale 5, min 1, max 5) quadruple.
    let u = PointRasteriserConfiguration().pointSizing.uniforms
    #expect(u.mode == .screenSpace)
    #expect(u.scale == 5 && u.minimumPixels == 1 && u.maximumPixels == 5)
}

@Test func pointSizeUniformsApplyRenderScaleToPixelsOnly() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.renderScale = 2

    // Screen-space: the diameter is a pixel count, so it supersamples with the
    // render scale to hold the on-screen footprint constant.
    rasteriser.configuration.pointSizing = .screenSpace(pixels: 6)
    var u = rasteriser.pointSizeUniforms
    #expect(u.mode == .screenSpace && u.scale == 12)

    // World-space: the radius is a scene-unit length and must NOT be scaled;
    // only the pixel band is.
    rasteriser.configuration.pointSizing = .worldSpace(radius: 0.05, minimumPixels: 2, maximumPixels: 10)
    u = rasteriser.pointSizeUniforms
    #expect(u.mode == .worldSpace)
    #expect(u.scale == 0.05, "a world-space radius is metric — renderScale must not touch it")
    #expect(u.minimum == 4 && u.maximum == 20)
}

// MARK: - Configuration.validate()

@Test func validateFlagsInertCLODKnobs() {
    var config = PointRasteriserConfiguration()
    #expect(config.validate().isEmpty, "the default configuration must be warning-free")

    config.enableCLOD = false
    #expect(config.validate().isEmpty, "CLOD off with default LOD knobs says nothing inert")

    config.lodBias = 3
    let warnings = config.validate()
    #expect(warnings.count == 1)
    #expect(warnings.first?.severity == .warning)
    #expect(warnings.first?.message.contains("enableCLOD") == true)
}

@Test func validateFlagsAntialiasingCancellingSimdAggregation() {
    var config = PointRasteriserConfiguration()
    config.pointEdgeAntialiasing = true
    config.enableSimdAggregation = true
    let warnings = config.validate()
    #expect(warnings.count == 1)
    #expect(warnings.first?.message.contains("enableSimdAggregation") == true)

    // And antialiasing is inert altogether in nearest-point mode.
    config.enableSimdAggregation = false
    config.renderMode = .nearestPoint
    #expect(config.validate().count == 1)
}

@Test func rasteriserRoutesConfigurationWarningsThroughDiagnostics() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    #expect(rasteriser.diagnostics.isEmpty)

    var config = PointRasteriserConfiguration()
    config.enableCLOD = false
    config.enableLODDither = false
    rasteriser.configuration = config
    // Re-assigning the same configuration every frame (the common consumer
    // pattern) must not re-report: the Equatable guard skips it, and the
    // diagnostics channel deduplicates identical messages anyway.
    for _ in 0 ..< 5 { rasteriser.configuration = config }

    let reported = rasteriser.diagnostics.filter { $0.pass == PointRasteriserConfiguration.diagnosticPass }
    #expect(reported.count == 1, "expected one deduplicated Configuration warning, got \(reported.map(\.description))")
    #expect(reported.first?.severity == .warning)
    #expect(reported.first?.message.contains("enableCLOD") == true)

    // A config change that alters the *content* of the warning is a new message
    // and does come through — dedup is per message, not per check.
    config.lodBias = 2
    rasteriser.configuration = config
    #expect(rasteriser.diagnostics.filter { $0.pass == PointRasteriserConfiguration.diagnosticPass }.count == 2)
}

// MARK: - Per-pass effect activation (C2)

/// A displacement kernel that compiles but does nothing observable — we're
/// testing slot ownership, not pixels.
private func noopDisplacementKernelURL() -> URL {
    let source = """
    kernel void computeDisplacement(uint id [[thread_position_in_grid]], SCR_DISPLACEMENT_KERNEL_BUFFERS) {
        RasterBatch batch; uint pointIndex; uint localOffset;
        if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        displacements[pointIndex] = float3(0.0);
    }
    """
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("slot-disp-\(UUID().uuidString).metal")
    try! source.write(to: url, atomically: true, encoding: .utf8)
    return url
}

private func noopTintKernelURL() -> URL {
    let source = """
    kernel void computeTint(uint id [[thread_position_in_grid]], SCR_TINT_KERNEL_BUFFERS) {
        RasterBatch batch; uint pointIndex; uint localOffset;
        if (!scr_resolveTintThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        tints[pointIndex] = float4(0.0);
    }
    """
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("slot-tint-\(UUID().uuidString).metal")
    try! source.write(to: url, atomically: true, encoding: .utf8)
    return url
}

/// The C2 contract: `disable()` on a pass that does NOT hold the slot must not
/// switch off the pass that does. Pre-0.2.0 both passes wrote one global
/// `configuration.applyDisplacement` flag, so this ordering killed the effect.
@Test func disablingAnInactiveDisplacementPassLeavesTheActiveOneRunning() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.addPointCloud(PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 8)))

    let active = DisplacementPass(rasteriser: rasteriser, kernelURL: noopDisplacementKernelURL(), live: false)
    let idle = DisplacementPass(rasteriser: rasteriser, kernelURL: noopDisplacementKernelURL(), live: false)
    #expect(active.isReady && idle.isReady, "both kernels must compile: \(String(describing: active.lastError))")
    #expect(!rasteriser.isDisplacementActive, "no pass has encoded yet")

    guard let cb = context.commandQueue.makeCommandBuffer() else { Issue.record("no command buffer"); return }
    active.encode(commandBuffer: cb)
    #expect(rasteriser.isDisplacementActive)

    // The loser calls disable() every frame — the consumer pattern this design
    // exists to make safe.
    idle.disable()
    #expect(rasteriser.isDisplacementActive, "an inactive pass must not be able to switch off the active one")

    // The owner can still release it.
    active.disable()
    #expect(!rasteriser.isDisplacementActive)
    cb.commit()
    cb.waitUntilCompleted()
}

@Test func tintSlotIsPassScopedAndCarriesTheActivePassCoverageMode() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.addPointCloud(PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 8)))

    let mixing = TintPass(rasteriser: rasteriser, kernelURL: noopTintKernelURL(), live: false)
    let coverage = TintPass(rasteriser: rasteriser, kernelURL: noopTintKernelURL(), live: false)
    coverage.alphaIsCoverage = true
    #expect(mixing.isReady && coverage.isReady)

    guard let cb = context.commandQueue.makeCommandBuffer() else { Issue.record("no command buffer"); return }

    mixing.encode(commandBuffer: cb)
    #expect(rasteriser.isTintActive && !rasteriser.isTintAlphaCoverage)

    // A later claim wins, and brings its own coverage mode with it.
    coverage.encode(commandBuffer: cb)
    #expect(rasteriser.isTintAlphaCoverage, "the rasteriser must read the ACTIVE tint pass's alphaIsCoverage")

    // The displaced pass calling disable() must not switch off the new owner.
    mixing.disable()
    #expect(rasteriser.isTintActive && rasteriser.isTintAlphaCoverage)

    coverage.disable()
    #expect(!rasteriser.isTintActive && !rasteriser.isTintAlphaCoverage)
    cb.commit()
    cb.waitUntilCompleted()
}

/// The slot persists across frames until released — the pre-0.2.0 flag lifetime,
/// which the DeepSpace-style "encode once, keep drawing" choreography relies on.
@Test func displacementSlotPersistsAcrossFramesUntilDisabled() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    let cloud = PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 8))
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (128, 128), scaleFactor: 1)

    let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: noopDisplacementKernelURL(), live: false)
    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 100, fov: 45)

    guard let first = context.commandQueue.makeCommandBuffer() else { Issue.record("no command buffer"); return }
    pass.encode(commandBuffer: first)
    rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, 128, 128), index: 0)
    try rasteriser.encode(first)
    first.commit(); first.waitUntilCompleted()
    #expect(rasteriser.isDisplacementActive)

    // A frame with no displacement encode at all: the slot survives.
    guard let second = context.commandQueue.makeCommandBuffer() else { Issue.record("no command buffer"); return }
    rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, 128, 128), index: 0)
    try rasteriser.encode(second)
    second.commit(); second.waitUntilCompleted()
    #expect(rasteriser.isDisplacementActive, "the slot must persist across frames until disable()")
}

// MARK: - Sketch preamble ABI

@Test func sketchPreamblesAreByteIdenticalToTheirReferenceCopies() {
    // The refactor that folded both preambles into one template must not have
    // moved a single byte: user kernels compile against this exact text.
    #expect(ScrSketchPreamble.displacement == ScrSketchPreambleReference.displacement)
    #expect(ScrSketchPreamble.tint == ScrSketchPreambleReference.tint)
}
