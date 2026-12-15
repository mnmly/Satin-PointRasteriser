import Metal
import Satin
import simd

/// Depth pass over the compacted LOD point cloud (one thread per LOD point,
/// indirect dispatch). See `DepthPass/Shaders.metal`.
final class DepthPassProcessor: PointProjectionProcessor {
    var applyDisplacement: Bool = false { didSet { pushUniforms() } }
    var applyTint: Bool = false { didSet { pushUniforms() } }
    var tintAlphaIsCoverage: Bool = false { didSet { pushUniforms() } }
    /// Coverage mode only: a point stops writing depth (stops occluding) once its
    /// tint alpha reaches this. See ``TintPass/occlusionThreshold``.
    var tintOcclusionThreshold: Float = 0.5 { didSet { pushUniforms() } }

    var lodPositionsBuffer: MTLBuffer? { didSet { set(lodPositionsBuffer, index: .Custom0) } }
    var filesBuffer: MTLBuffer? { didSet { set(filesBuffer, index: .Custom1) } }
    /// Byte offset into ``filesBuffer`` for the current ring slot.
    var filesBufferOffset: Int = 0
    var pixelBuffer: MTLBuffer? { didSet { set(pixelBuffer, index: .Custom2) } }
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom3) } }
    /// Pack-order source index per LOD point (displacement/tint lookup key).
    var lodSourceIndicesBuffer: MTLBuffer? { didSet { set(lodSourceIndicesBuffer, index: .Custom4) } }
    /// Per-point displacement (`float3`); must be bound (stand-in when unused).
    var displacementBuffer: MTLBuffer? { didSet { set(displacementBuffer, index: .Custom5) } }
    /// Per-point tint (`float4`); must be bound (stand-in when unused).
    var tintBuffer: MTLBuffer? { didSet { set(tintBuffer, index: .Custom6) } }

    /// Per-cloud indirect dispatch args (threadgroup count) written by the
    /// finalize pass; drives the point-count-driven dispatch.
    var indirectArgsBuffer: MTLBuffer?
    var indirectArgsBufferOffset: Int = 0
    /// CPU-side upper bound on the LOD point count. > 0 dispatches that many
    /// threads directly instead of reading ``indirectArgsBuffer``.
    var lodCapacity: Int = 0

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        if let filesBuffer {
            computeEncoder.setBuffer(filesBuffer, offset: filesBufferOffset, index: ComputeBufferIndex.Custom1.rawValue)
        }
    }

    override func pushUniforms() {
        super.pushUniforms()
        set("applyDisplacement", applyDisplacement ? 1 : 0)
        set("applyTint", applyTint ? 1 : 0)
        set("tintAlphaIsCoverage", tintAlphaIsCoverage ? 1 : 0)
        set("tintOcclusionThreshold", tintOcclusionThreshold)
    }

    var isEncodeReady: Bool {
        screenSize.x > 0 && screenSize.y > 0
            && lodPositionsBuffer != nil
            && filesBuffer != nil
            && pixelBuffer != nil
            && lodStatsBuffer != nil
            && lodSourceIndicesBuffer != nil
            && displacementBuffer != nil
            && tintBuffer != nil
            && indirectArgsBuffer != nil
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: isEncodeReady)
    }

#if os(macOS) || os(iOS) || os(visionOS)
    override func dispatchThreads(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        dispatchThreadgroups(computeEncoder: computeEncoder, pipeline: pipeline, iteration: iteration)
    }
#endif

    override func dispatchThreadgroups(computeEncoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, iteration: Int) {
        if lodCapacity > 0 {
            let groups = (lodCapacity + pointRasteriserThreadsPerGroup - 1) / pointRasteriserThreadsPerGroup
            computeEncoder.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pointRasteriserThreadsPerGroup, height: 1, depth: 1)
            )
            return
        }
        guard let indirectArgsBuffer else { return }
        computeEncoder.dispatchThreadgroups(
            indirectBuffer: indirectArgsBuffer,
            indirectBufferOffset: indirectArgsBufferOffset,
            threadsPerThreadgroup: MTLSize(width: pointRasteriserThreadsPerGroup, height: 1, depth: 1)
        )
    }
}
