import Metal
import Satin
import simd

/// Resolves the `RasterPixel` accumulation buffer into the output color +
/// reverse-Z depth textures (one thread per pixel). See `Resolve/Shaders.metal`.
final class ResolveProcessor: BasePointRasteriserProcessor {
    var width: Int = 0 { didSet { pushUniforms() } }
    var height: Int = 0 { didSet { pushUniforms() } }
    var backgroundColor: SIMD4<Float> = .zero { didSet { pushUniforms() } }
    /// Inverse projection matrix, for reconstructing view-space positions from
    /// the pixel buffer's reverse-Z depths in the rejection operator.
    var invProjectionMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var enablePointRejection: Bool = false { didSet { pushUniforms() } }
    var rejectionConeThreshold: Float = 0.5 { didSet { pushUniforms() } }
    var isOrthographic: Bool = false { didSet { pushUniforms() } }
    /// Resolve the weighted-blended-OIT accumulation (translucent defocus /
    /// motion blur) instead of the count-average.
    var coverageEnabled: Bool = false { didSet { pushUniforms() } }
    /// Relative reverse-Z band within which a nearer neighbor is treated as the
    /// same splatted surface (not an occluder) in the rejection cone test, so
    /// multi-pixel splats don't self-reject into black rims. Mirrors the color
    /// pass's same-surface tolerance.
    var depthTolerance: Float = 0.01 { didSet { pushUniforms() } }
    /// Resolve the coverage-weighted accumulation with linear-coverage alpha
    /// (analytic per-point edge antialiasing). Mutually superseded by
    /// ``coverageEnabled`` (OIT), which resolves earlier.
    var edgeAntialias: Bool = false { didSet { pushUniforms() } }

    var pixelBuffer: MTLBuffer? { didSet { set(pixelBuffer, index: .Custom0) } }
    var outputTexture: MTLTexture? { didSet { set(outputTexture, index: .Custom0) } }
    /// Per-pixel reverse-Z NDC depth (R32Float; 0 = no cloud).
    var depthTexture: MTLTexture? { didSet { set(depthTexture, index: .Custom1) } }

    override func pushUniforms() {
        super.pushUniforms()
        set("screenSize", simd_int2(Int32(width), Int32(height)))
        set("backgroundColor", backgroundColor)
        set("invProjectionMatrix", invProjectionMatrix)
        set("enablePointRejection", enablePointRejection ? 1 : 0)
        set("rejectionConeThreshold", rejectionConeThreshold)
        set("isOrthographic", isOrthographic ? 1 : 0)
        set("coverageEnabled", coverageEnabled ? 1 : 0)
        set("depthTolerance", depthTolerance)
        set("edgeAntialias", edgeAntialias ? 1 : 0)
    }

    override func update(_ commandBuffer: MTLCommandBuffer, iterations: Int = 1) throws {
        try encodeIfReady(commandBuffer, isReady: width > 0 && height > 0 && pixelBuffer != nil && outputTexture != nil && depthTexture != nil)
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
