import Metal
import Satin

/// Zeroes the screen-sized `RasterPixel` accumulation buffer. See `Clear/Shaders.metal`.
final class ClearProcessor: BasePointRasteriserProcessor {
    var pixelCount: Int = 0 { didSet { pushUniforms() } }

    var pixelBuffer: MTLBuffer? {
        didSet { set(pixelBuffer, index: .Custom0) }
    }

    override func pushUniforms() {
        super.pushUniforms()
        set("pixelCount", pixelCount)
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: pixelCount > 0 && pixelBuffer != nil)
    }

#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        computeEncoder.dispatchThreads(
            MTLSize(width: pixelCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(pipeline.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1)
        )
    }
#endif

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        let threads = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        computeEncoder.dispatchThreadgroups(
            MTLSize(width: (pixelCount + threads - 1) / threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1)
        )
    }
}
