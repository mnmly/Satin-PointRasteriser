import Metal
import Satin
import simd

// The direct path: a cloud's batches are culled into a list of visible batches
// and the depth/colour passes decode points straight from the source buffers,
// one threadgroup per visible batch. Nothing is copied per point, so there is
// no LOD set to allocate or to keep in step with the camera.

/// Byte-identical to the Metal `VisibleBatch`; only its stride is used here.
struct VisibleBatch {
    var batchIndex: UInt32 = 0
    var activePoints: UInt32 = 0
    var level: Int32 = 0
    var lodThreshold: Float = 0
}

/// Per-batch cull for the direct path: one thread per source batch, appending
/// survivors to a cloud's visible-batch list. See `DirectCull/Shaders.metal`.
final class DirectCullProcessor: BasePointRasteriserProcessor {
    /// Source batches (slots) to test. Per-cloud, bound via `setBytes`.
    var batchCount: Int = 0

    var screenSize: SIMD2<UInt32> = .zero { didSet { pushUniforms() } }
    var viewMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var projectionMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var enableFrustumCulling: Bool = true { didSet { pushUniforms() } }
    var lodBias: Int = 0 { didSet { pushUniforms() } }
    var enableCLOD: Bool = true { didSet { pushUniforms() } }

    var batchesBuffer: MTLBuffer? { didSet { set(batchesBuffer, index: .Custom0) } }
    var filesBuffer: MTLBuffer? { didSet { set(filesBuffer, index: .Custom1) } }
    /// Byte offset into ``filesBuffer`` for the current ring slot.
    var filesBufferOffset: Int = 0
    var visibleBatchesBuffer: MTLBuffer? { didSet { set(visibleBatchesBuffer, index: .Custom2) } }
    var statsBuffer: MTLBuffer? { didSet { set(statsBuffer, index: .Custom3) } }

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        if let filesBuffer {
            computeEncoder.setBuffer(filesBuffer, offset: filesBufferOffset, index: ComputeBufferIndex.Custom1.rawValue)
        }
        var count = UInt32(batchCount)
        computeEncoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: ComputeBufferIndex.Custom4.rawValue)
    }

    override func pushUniforms() {
        super.pushUniforms()
        set("screenSize", simd_int2(Int32(screenSize.x), Int32(screenSize.y)))
        set("viewMatrix", viewMatrix)
        set("projectionMatrix", projectionMatrix)
        set("enableFrustumCulling", enableFrustumCulling ? 1 : 0)
        set("lodBias", lodBias)
        set("enableCLOD", enableCLOD ? 1 : 0)
    }

    var isEncodeReady: Bool {
        batchCount > 0
            && screenSize.x > 0 && screenSize.y > 0
            && batchesBuffer != nil && filesBuffer != nil
            && visibleBatchesBuffer != nil && statsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }

    private static let threadsPerGroup = 32

#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        dispatchThreadgroups(computeEncoder: computeEncoder, pipeline: pipeline, iteration: iteration)
    }
#endif

    // The kernel ignores threads past `batchCount`, so the grid is rounded up
    // to whole groups of the thread-execution width.
    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        guard batchCount > 0 else { return }
        computeEncoder.dispatchThreadgroups(
            MTLSize(width: (batchCount + Self.threadsPerGroup - 1) / Self.threadsPerGroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerGroup, height: 1, depth: 1)
        )
    }
}

/// Depth pass of the direct path. Inherits the uniforms and the shared
/// bindings (files, pixels, stats, displacement, tint) from
/// ``DepthPassProcessor``; the LOD-set bindings it does not use are replaced by
/// the visible-batch list and the source buffers. See `DirectDepth/Shaders.metal`.
final class DirectDepthProcessor: DepthPassProcessor {
    var lodDither: Bool = true { didSet { pushUniforms() } }

    var visibleBatchesBuffer: MTLBuffer? { didSet { set(visibleBatchesBuffer, index: .Custom0) } }
    var batchesBuffer: MTLBuffer? { didSet { set(batchesBuffer, index: .Custom4) } }
    var xyzLowBuffer: MTLBuffer? { didSet { set(xyzLowBuffer, index: .Custom7) } }
    var xyzMedBuffer: MTLBuffer? { didSet { set(xyzMedBuffer, index: .Custom8) } }
    var xyzHighBuffer: MTLBuffer? { didSet { set(xyzHighBuffer, index: .Custom9) } }
    var levelsBuffer: MTLBuffer? { didSet { set(levelsBuffer, index: .Custom10) } }

    /// > 0 dispatches one threadgroup per batch slot instead of reading
    /// ``DepthPassProcessor/indirectArgsBuffer`` (hardware without indirect
    /// dispatch); the kernel skips groups past the visible count.
    var directBatchCount: Int = 0

    override func pushUniforms() {
        super.pushUniforms()
        set("lodDither", lodDither ? 1 : 0)
    }

    override var isEncodeReady: Bool {
        screenSize.x > 0 && screenSize.y > 0
            && visibleBatchesBuffer != nil && batchesBuffer != nil
            && xyzLowBuffer != nil && xyzMedBuffer != nil && xyzHighBuffer != nil && levelsBuffer != nil
            && filesBuffer != nil && pixelBuffer != nil && lodStatsBuffer != nil
            && displacementBuffer != nil && tintBuffer != nil
            && indirectArgsBuffer != nil
    }

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        dispatchDirect(computeEncoder, batchCount: directBatchCount, indirectArgs: indirectArgsBuffer, offset: indirectArgsBufferOffset)
    }
}

/// Colour pass of the direct path; the counterpart of ``DirectDepthProcessor``.
/// The inherited `lodColorsBuffer` binding carries the cloud's *source* colours
/// here. See `DirectColor/Shaders.metal`.
final class DirectColorProcessor: ColorPassProcessor {
    var lodDither: Bool = true { didSet { pushUniforms() } }

    var visibleBatchesBuffer: MTLBuffer? { didSet { set(visibleBatchesBuffer, index: .Custom0) } }
    var batchesBuffer: MTLBuffer? { didSet { set(batchesBuffer, index: .Custom5) } }
    var xyzLowBuffer: MTLBuffer? { didSet { set(xyzLowBuffer, index: .Custom9) } }
    var xyzMedBuffer: MTLBuffer? { didSet { set(xyzMedBuffer, index: .Custom10) } }
    /// Bound at raw indices past Satin's custom slots.
    var xyzHighBuffer: MTLBuffer?
    var levelsBuffer: MTLBuffer?

    var directBatchCount: Int = 0

    private static let xyzHighIndex = 12
    private static let levelsIndex = 13

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        super.applyAdditionalBindings(computeEncoder)
        computeEncoder.setBuffer(xyzHighBuffer, offset: 0, index: Self.xyzHighIndex)
        computeEncoder.setBuffer(levelsBuffer, offset: 0, index: Self.levelsIndex)
    }

    override func pushUniforms() {
        super.pushUniforms()
        set("lodDither", lodDither ? 1 : 0)
    }

    override var isEncodeReady: Bool {
        screenSize.x > 0 && screenSize.y > 0
            && visibleBatchesBuffer != nil && batchesBuffer != nil
            && xyzLowBuffer != nil && xyzMedBuffer != nil && xyzHighBuffer != nil && levelsBuffer != nil
            && lodColorsBuffer != nil
            && filesBuffer != nil && pixelBuffer != nil && lodStatsBuffer != nil
            && displacementBuffer != nil && tintBuffer != nil && prevDisplacementBuffer != nil
            && indirectArgsBuffer != nil
    }

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        dispatchDirect(computeEncoder, batchCount: directBatchCount, indirectArgs: indirectArgsBuffer, offset: indirectArgsBufferOffset)
    }
}

/// One threadgroup per visible batch: from the indirect args the finalize pass
/// wrote, or one per batch slot where indirect dispatch is unavailable.
private func dispatchDirect(_ computeEncoder: MTLComputeCommandEncoder, batchCount: Int, indirectArgs: MTLBuffer?, offset: Int) {
    let threads = MTLSize(width: pointRasteriserThreadsPerGroup, height: 1, depth: 1)
    if batchCount > 0 {
        computeEncoder.dispatchThreadgroups(MTLSize(width: batchCount, height: 1, depth: 1), threadsPerThreadgroup: threads)
    } else if let indirectArgs {
        computeEncoder.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: offset, threadsPerThreadgroup: threads)
    }
}
