import Foundation

/// Where the package's Metal sources live.
///
/// Every kernel in this package — the pass processors, the GPU packer, and the
/// 64-bit-atomics probe — is compiled from source at runtime out of the
/// `Pipelines` directory copied into the `SatinPointRasteriser` resource bundle
/// (mirroring the sibling `Satin-ComputeRasteriser` package's
/// `MetalFileCompiler`/`Bundle.module` pattern).
///
/// Point ``pipelinesURL`` somewhere else *before* creating a ``PointRasteriser``
/// (or a ``GPUPacker``) if you vend those resources yourself — e.g. an app that
/// copies the shaders into its own bundle, or a test that deliberately breaks
/// the path. Processors capture the URL when they are constructed, so changing
/// it afterwards has no effect on anything already built.
public enum PointRasteriserResources {
    /// URL of the `Pipelines` resource directory. Defaults to the one inside
    /// this package's `Bundle.module`.
    public nonisolated(unsafe) static var pipelinesURL: URL = {
        Bundle.module.resourceURL!.appendingPathComponent("Pipelines")
    }()
}
