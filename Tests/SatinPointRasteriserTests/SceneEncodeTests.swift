#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinPointRasteriser

// The Satin-driven path: a rasteriser in a scene drawn by a `RenderEncoder`
// gets its view (camera matrices + viewport) and command buffer from
// `encode(in:)`, with no manual `update(...)` call. GPU-less CI hosts return early.

@Test func sceneDrawDrivesTheRasteriserThroughEncodeIn() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }

    let w = 160, h = 96
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .bgra8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    var cfg = PointRasteriserConfiguration()
    cfg.enableCLOD = false; cfg.holeFillIterations = 0; cfg.pointSizing = .screenSpace(pixels: 4)
    rasteriser.configuration = cfg
    rasteriser.addPointCloud(PointRasteriserPointCloud(context: context, packed: PointCloudFixtures.cubeGrid(pointsPerAxis: 16)))
    // Deliberately no `resize`: the viewport must come from the submission's view.

    let scene = Object(context: context, label: "Scene", [rasteriser])
    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 100, fov: 45)
    camera.aspect = Float(w) / Float(h)
    camera.lookAt(target: .zero)
    let renderEncoder = RenderEncoder(context: context)
    renderEncoder.resize((Float(w), Float(h)))

    let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
    colorDesc.usage = [.renderTarget, .shaderRead]
    colorDesc.storageMode = .private
    let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: w, height: h, mipmapped: false)
    depthDesc.usage = [.renderTarget]
    depthDesc.storageMode = .private
    guard let color = device.makeTexture(descriptor: colorDesc),
          let depth = device.makeTexture(descriptor: depthDesc) else { Issue.record("textures failed"); return }

    var frame = FrameTime.zero
    for frameNumber in 0 ..< 2 {
        if frameNumber > 0 { frame = FrameTime(time: Double(frameNumber) / 60, deltaTime: 1.0 / 60, displayTime: nil, systemTime: 0, hostMediaTime: 0, frameNumber: frameNumber) }
        guard let cb = context.commandQueue.makeCommandBuffer() else { Issue.record("command buffer failed"); return }
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = color
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rpd.colorAttachments[0].storeAction = .store
        rpd.depthAttachment.texture = depth
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.clearDepth = 0
        rpd.depthAttachment.storeAction = .store
        try renderEncoder.draw(frame: frame, renderPassDescriptor: rpd, commandBuffer: cb, scene: scene, camera: camera)
        try rasteriser.draw(renderPassDescriptor: rpd, commandBuffer: cb)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed, "frame \(frameNumber): \(String(describing: cb.error))")
    }

    #expect(rasteriser.diagnostics.isEmpty, "scene-driven encode must not look un-updated: \(rasteriser.diagnostics)")
    guard let output = rasteriser.outputTexture else { Issue.record("no output texture"); return }
    #expect(output.width == w && output.height == h, "resources sized from the view's viewport")

    // The composited target shows the cloud.
    guard let staging = device.makeBuffer(length: w * h * 4, options: .storageModeShared),
          let cb = context.commandQueue.makeCommandBuffer(),
          let blit = cb.makeBlitCommandEncoder() else { Issue.record("readback failed"); return }
    blit.copy(from: color, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: w, height: h, depth: 1),
              to: staging, destinationOffset: 0, destinationBytesPerRow: w * 4, destinationBytesPerImage: w * h * 4)
    blit.endEncoding()
    cb.commit(); cb.waitUntilCompleted()
    let px = staging.contents().bindMemory(to: UInt8.self, capacity: w * h * 4)
    var covered = 0
    for i in 0 ..< (w * h) where px[i * 4 + 3] > 0 { covered += 1 }
    #expect(covered > 0, "the scene-driven cloud must composite into the target")
}
#endif
