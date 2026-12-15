import Metal
import Satin
import simd

/// Neighbor-average hole fill over color + depth, one dispatch per iteration.
/// The caller ping-pongs the input/output textures between iterations. See
/// `HoleFill/Shaders.metal`.
final class HoleFillProcessor: BasePointRasteriserProcessor {
    var width: Int = 0 { didSet { pushUniforms() } }
    var height: Int = 0 { didSet { pushUniforms() } }

    var inputColorTexture: MTLTexture? { didSet { set(inputColorTexture, index: .Custom0) } }
    var inputDepthTexture: MTLTexture? { didSet { set(inputDepthTexture, index: .Custom1) } }
    var outputColorTexture: MTLTexture? { didSet { set(outputColorTexture, index: .Custom2) } }
    var outputDepthTexture: MTLTexture? { didSet { set(outputDepthTexture, index: .Custom3) } }

    override func pushUniforms() {
        super.pushUniforms()
        set("screenSize", simd_int2(Int32(width), Int32(height)))
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(
            commandBuffer,
            isReady: width > 0 && height > 0
                && inputColorTexture != nil && inputDepthTexture != nil
                && outputColorTexture != nil && outputDepthTexture != nil
        )
    }

#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        let tw = max(pipeline.threadExecutionWidth, 1)
        let th = max(1, pipeline.maxTotalThreadsPerThreadgroup / tw)
        computeEncoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(tw, width), height: min(th, height), depth: 1)
        )
    }
#endif

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        let tw = 16
        let th = 16
        computeEncoder.dispatchThreadgroups(
            MTLSize(width: (width + tw - 1) / tw, height: (height + th - 1) / th, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1)
        )
    }
}
