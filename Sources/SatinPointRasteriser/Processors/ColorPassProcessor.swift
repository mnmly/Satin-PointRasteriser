import Metal
import Satin
import simd

/// Color pass over the compacted LOD point cloud (one thread per LOD point,
/// indirect dispatch). See `ColorPass/Shaders.metal`.
final class ColorPassProcessor: PointProjectionProcessor {
    var depthTolerance: Float = 0.01 { didSet { pushUniforms() } }
    var colorizeChunks: Bool = false { didSet { pushUniforms() } }
    var colorizeOverdraw: Bool = false { didSet { pushUniforms() } }
    var applyDisplacement: Bool = false { didSet { pushUniforms() } }
    var applyTint: Bool = false { didSet { pushUniforms() } }
    var tintAlphaIsCoverage: Bool = false { didSet { pushUniforms() } }
    /// Mirrors ``DepthPassProcessor/tintOcclusionThreshold`` so both passes agree
    /// on which points occlude. See ``TintPass/occlusionThreshold``.
    var tintOcclusionThreshold: Float = 0.5 { didSet { pushUniforms() } }
    var motionBlur: Float = 0.0 { didSet { pushUniforms() } }
    var motionBlurSamples: Int = 8 { didSet { pushUniforms() } }
    var motionBlurMaxSpread: Float = 64.0 { didSet { pushUniforms() } }
    /// Analytic per-point edge antialiasing: weight each splat pixel by its
    /// circular coverage and accumulate coverage-weighted fixed-point color.
    var antialiasEdges: Bool = false { didSet { pushUniforms() } }

    var lodPositionsBuffer: MTLBuffer? { didSet { set(lodPositionsBuffer, index: .Custom0) } }
    var lodColorsBuffer: MTLBuffer? { didSet { set(lodColorsBuffer, index: .Custom1) } }
    var filesBuffer: MTLBuffer? { didSet { set(filesBuffer, index: .Custom2) } }
    /// Byte offset into ``filesBuffer`` for the current ring slot.
    var filesBufferOffset: Int = 0
    var pixelBuffer: MTLBuffer? { didSet { set(pixelBuffer, index: .Custom3) } }
    var lodStatsBuffer: MTLBuffer? { didSet { set(lodStatsBuffer, index: .Custom4) } }
    var lodSourceIndicesBuffer: MTLBuffer? { didSet { set(lodSourceIndicesBuffer, index: .Custom5) } }
    /// Per-point displacement (`float3`); must be bound (stand-in when unused).
    var displacementBuffer: MTLBuffer? { didSet { set(displacementBuffer, index: .Custom6) } }
    /// Per-point tint (`float4`); must be bound (stand-in when unused).
    var tintBuffer: MTLBuffer? { didSet { set(tintBuffer, index: .Custom7) } }
    /// Previous-frame displacement for motion-blur velocity; must be bound
    /// (falls back to ``displacementBuffer`` for zero velocity).
    var prevDisplacementBuffer: MTLBuffer? { didSet { set(prevDisplacementBuffer, index: .Custom8) } }

    var indirectArgsBuffer: MTLBuffer?
    var indirectArgsBufferOffset: Int = 0
    /// CPU-side upper bound on the LOD point count. > 0 dispatches that many
    /// threads directly instead of reading ``indirectArgsBuffer``.
    var lodCapacity: Int = 0

    override func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {
        if let filesBuffer {
            computeEncoder.setBuffer(filesBuffer, offset: filesBufferOffset, index: ComputeBufferIndex.Custom2.rawValue)
        }
    }

    override func pushUniforms() {
        super.pushUniforms()
        set("depthTolerance", depthTolerance)
        set("colorizeChunks", colorizeChunks ? 1 : 0)
        set("colorizeOverdraw", colorizeOverdraw ? 1 : 0)
        set("applyDisplacement", applyDisplacement ? 1 : 0)
        set("applyTint", applyTint ? 1 : 0)
        set("tintAlphaIsCoverage", tintAlphaIsCoverage ? 1 : 0)
        set("tintOcclusionThreshold", tintOcclusionThreshold)
        set("motionBlur", motionBlur)
        set("motionBlurSamples", motionBlurSamples)
        set("motionBlurMaxSpread", motionBlurMaxSpread)
        set("antialiasEdges", antialiasEdges ? 1 : 0)
    }

    var isEncodeReady: Bool {
        screenSize.x > 0 && screenSize.y > 0
            && lodPositionsBuffer != nil
            && lodColorsBuffer != nil
            && filesBuffer != nil
            && pixelBuffer != nil
            && lodStatsBuffer != nil
            && lodSourceIndicesBuffer != nil
            && displacementBuffer != nil
            && tintBuffer != nil
            && prevDisplacementBuffer != nil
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
