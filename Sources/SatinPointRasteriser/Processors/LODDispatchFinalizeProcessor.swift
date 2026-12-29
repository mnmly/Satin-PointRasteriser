import Metal
import Satin

/// Single-thread pass: reads the LOD survivor count, clamps it to the cloud's
/// capacity, and writes the indirect dispatch args for the depth/color passes.
/// See `LODDispatchFinalize/Shaders.metal`.
final class LODDispatchFinalizeProcessor: BasePointRasteriserProcessor {
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom0) } }
    var dispatchArgsBuffer: MTLBuffer? { didSet { set(dispatchArgsBuffer, index: .Custom1) } }

    /// Per-cloud LOD capacity, bound via `setBytes` at Custom2.
    var lodCapacity: UInt32 = 0

    /// Items one threadgroup of the following passes consumes, bound via
    /// `setBytes` at Custom3: a full group of LOD points, or 1 visible batch on
    /// the direct path.
    var itemsPerGroup = UInt32(pointRasteriserThreadsPerGroup)

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        var capacity = lodCapacity
        computeEncoder.setBytes(&capacity, length: MemoryLayout<UInt32>.stride, index: ComputeBufferIndex.Custom2.rawValue)
        var items = max(itemsPerGroup, 1)
        computeEncoder.setBytes(&items, length: MemoryLayout<UInt32>.stride, index: ComputeBufferIndex.Custom3.rawValue)
    }

    var isEncodeReady: Bool {
        lodStatsBuffer != nil && dispatchArgsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }

    // Only thread 0 does work (the kernel guards `if gid != 0 return`), but we
    // dispatch a full SIMD group (32) so the threadgroup size stays a multiple of
    // the thread-execution width. `ComputeProcessor` builds its pipelines with
    // `threadGroupSizeIsMultipleOfThreadExecutionWidth = true` (Satin's default),
    // and a `(1,1,1)` dispatch violates that promise → a Metal validation abort
    // ("threadsPerThreadgroup … must be multiples of 32"). Matches the original
    // Satin-ComputeRasteriser `CullFinalizeProcessor`.
#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        computeEncoder.dispatchThreads(
            MTLSize(width: 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
#endif

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        computeEncoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
}
