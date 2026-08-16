import Metal
import Satin
import simd

/// Shared base for every pass that projects source points to screen space: the
/// depth pass, the color pass, and the three nearest-mode raster passes all
/// declare the *same* seven projection / point-size uniforms, so they live here
/// once instead of being re-declared (and re-mirrored into `setup()`) in each.
///
/// Each kernel that inherits this must declare all seven — they are pushed
/// unconditionally, and ``BasePointRasteriserProcessor``'s uniform audit reports
/// any the kernel doesn't have.
class PointProjectionProcessor: BasePointRasteriserProcessor {
    var screenSize: SIMD2<UInt32> = .zero { didSet { pushUniforms() } }
    var viewMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var projectionMatrix: simd_float4x4 = matrix_identity_float4x4 { didSet { pushUniforms() } }
    var pointSizeMode: PointSizeMode = .screenSpace { didSet { pushUniforms() } }
    var minimumPointSize: Float = 1.0 { didSet { pushUniforms() } }
    var maximumPointSize: Float = 1.0 { didSet { pushUniforms() } }
    var pointSizeScale: Float = 1.0 { didSet { pushUniforms() } }

    override func pushUniforms() {
        super.pushUniforms()
        set("screenSize", simd_int2(Int32(screenSize.x), Int32(screenSize.y)))
        set("viewMatrix", viewMatrix)
        set("projectionMatrix", projectionMatrix)
        set("pointSizeMode", Int(pointSizeMode.rawValue))
        set("minimumPointSize", minimumPointSize)
        set("maximumPointSize", maximumPointSize)
        set("pointSizeScale", pointSizeScale)
    }
}
