import Metal
import Satin
import simd

/// Files-ring binding + indirect dispatch shared by the nearest-mode
/// rasterization passes (winner64 / depth / index), on top of the projection /
/// point-size uniforms in ``PointProjectionProcessor``.
class NearestRasterProcessor: PointProjectionProcessor {
    var lodPositionsBuffer: MTLBuffer? { didSet { set(lodPositionsBuffer, index: .Custom0) } }
    var filesBuffer: MTLBuffer? { didSet { set(filesBuffer, index: .Custom1) } }
    var filesBufferOffset: Int = 0
    var indirectArgsBuffer: MTLBuffer?

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        if let filesBuffer {
            computeEncoder.setBuffer(filesBuffer, offset: filesBufferOffset, index: ComputeBufferIndex.Custom1.rawValue)
        }
    }

#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        dispatchThreadgroups(computeEncoder: computeEncoder, pipeline: pipeline, iteration: iteration)
    }
#endif

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        guard let indirectArgsBuffer else { return }
        computeEncoder.dispatchThreadgroups(
            indirectBuffer: indirectArgsBuffer,
            indirectBufferOffset: 0,
            threadsPerThreadgroup: MTLSize(width: pointRasteriserThreadsPerGroup, height: 1, depth: 1)
        )
    }
}

/// Apple9+ single-pass 64-bit winner selection. See `NearestWinner64/Shaders.metal`.
final class NearestWinner64Processor: NearestRasterProcessor {
    /// 64-bit packed depth|index winner buffer (`atomic_ulong` per pixel).
    var winnerBuffer: MTLBuffer? { didSet { set(winnerBuffer, index: .Custom2) } }
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom3) } }

    var isEncodeReady: Bool {
        screenSize.x > 0 && lodPositionsBuffer != nil && filesBuffer != nil
            && winnerBuffer != nil && lodStatsBuffer != nil && indirectArgsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }
}

/// Portable fallback pass 1: 32-bit nearest depth. See `NearestDepth/Shaders.metal`.
final class NearestDepthProcessor: NearestRasterProcessor {
    var depthsBuffer: MTLBuffer? { didSet { set(depthsBuffer, index: .Custom2) } }
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom3) } }

    var isEncodeReady: Bool {
        screenSize.x > 0 && lodPositionsBuffer != nil && filesBuffer != nil
            && depthsBuffer != nil && lodStatsBuffer != nil && indirectArgsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }
}

/// Portable fallback pass 2: winning lodIndex. See `NearestIndex/Shaders.metal`.
final class NearestIndexProcessor: NearestRasterProcessor {
    var depthsBuffer: MTLBuffer? { didSet { set(depthsBuffer, index: .Custom2) } }
    var indicesBuffer: MTLBuffer? { didSet { set(indicesBuffer, index: .Custom3) } }
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom4) } }

    var isEncodeReady: Bool {
        screenSize.x > 0 && lodPositionsBuffer != nil && filesBuffer != nil
            && depthsBuffer != nil && indicesBuffer != nil && lodStatsBuffer != nil && indirectArgsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }
}

/// Unpack the 64-bit winner buffer into uint depth + index buffers. One thread
/// per pixel. See `NearestSplit/Shaders.metal`.
final class NearestSplitProcessor: BasePointRasteriserProcessor {
    var pixelCount: Int = 0 { didSet { pushUniforms() } }
    var winnerBuffer: MTLBuffer? { didSet { set(winnerBuffer, index: .Custom0) } }
    var depthsBuffer: MTLBuffer? { didSet { set(depthsBuffer, index: .Custom1) } }
    var indicesBuffer: MTLBuffer? { didSet { set(indicesBuffer, index: .Custom2) } }

    override func pushUniforms() {
        super.pushUniforms()
        set("pixelCount", pixelCount)
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: pixelCount > 0 && winnerBuffer != nil && depthsBuffer != nil && indicesBuffer != nil)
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

/// Nearest reject + resolve (one thread per pixel). See `NearestResolve/Shaders.metal`.
final class NearestResolveProcessor: BasePointRasteriserProcessor {
    var width: Int = 0 { didSet { pushUniforms() } }
    var height: Int = 0 { didSet { pushUniforms() } }
    var backgroundColor: SIMD4<Float> = .zero { didSet { pushUniforms() } }
    var invProjectionMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var enablePointRejection: Bool = false { didSet { pushUniforms() } }
    var rejectionConeThreshold: Float = 0.5 { didSet { pushUniforms() } }
    var isOrthographic: Bool = false { didSet { pushUniforms() } }
    /// Relative reverse-Z band within which a nearer neighbor is treated as the
    /// same splatted surface (not an occluder) in the rejection cone test, so
    /// multi-pixel splats don't self-reject into black rims.
    var depthTolerance: Float = 0.01 { didSet { pushUniforms() } }

    var depthsBuffer: MTLBuffer? { didSet { set(depthsBuffer, index: .Custom0) } }
    var indicesBuffer: MTLBuffer? { didSet { set(indicesBuffer, index: .Custom1) } }
    var lodColorsBuffer: MTLBuffer? { didSet { set(lodColorsBuffer, index: .Custom2) } }
    var outputTexture: MTLTexture? { didSet { set(outputTexture, index: .Custom0) } }
    var depthTexture: MTLTexture? { didSet { set(depthTexture, index: .Custom1) } }

    override func pushUniforms() {
        super.pushUniforms()
        set("screenSize", simd_int2(Int32(width), Int32(height)))
        set("backgroundColor", backgroundColor)
        set("invProjectionMatrix", invProjectionMatrix)
        set("enablePointRejection", enablePointRejection ? 1 : 0)
        set("rejectionConeThreshold", rejectionConeThreshold)
        set("isOrthographic", isOrthographic ? 1 : 0)
        set("depthTolerance", depthTolerance)
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(
            commandBuffer,
            isReady: width > 0 && height > 0
                && depthsBuffer != nil && indicesBuffer != nil && lodColorsBuffer != nil
                && outputTexture != nil && depthTexture != nil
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
        let tw = 16, th = 16
        computeEncoder.dispatchThreadgroups(
            MTLSize(width: (width + tw - 1) / tw, height: (height + th - 1) / th, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1)
        )
    }
}
