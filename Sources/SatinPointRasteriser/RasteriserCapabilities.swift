import Foundation
import Metal
import Satin

/// GPU capabilities probed once from an `MTLDevice`, gating fast paths that
/// need Apple9+ hardware (e.g. 64-bit buffer atomics, MSL 3.1).
public struct RasteriserCapabilities: Sendable {
    /// `true` when the device reports `MTLGPUFamily.apple9` support (M5-class
    /// Apple GPUs and later).
    public let supportsApple9: Bool
    /// Whether the rasteriser should use the 64-bit packed depth+index atomic
    /// fast path. Unless overridden at init, this is ``supportsApple9`` **and**
    /// the result of ``verify64BitAtomics(device:)`` — the empirical probe, not
    /// just the family bit, so a driver that reports the feature but rejects the
    /// atomics falls back to the portable two-pass path instead of rendering
    /// nothing.
    public let use64BitAtomics: Bool
    /// Whether the raster passes may drive their thread count from the GPU-written
    /// dispatch-args buffer (`dispatchThreadgroups(indirectBuffer:)`).
    ///
    /// `AGXMetalG14X` (Apple8 and earlier — M1/M2 class) segfaults inside
    /// `executeIndirectKernelWithThreadgroupOptimization` on that call once a
    /// scene holds more than one cloud: the driver takes a "threadgroup
    /// optimization" branch and dereferences a null pointer in its own compute
    /// context. Metal API validation reports nothing — the arguments are legal.
    /// Apple9+ drivers are unaffected, so they keep the indirect path; older ones
    /// fall back to a direct dispatch bounded by the CPU-side LOD capacity (the
    /// kernels already early-out on `gid >= lodStats[2]`, so the surplus threads
    /// retire immediately).
    public let useIndirectDispatch: Bool
    /// Human-readable summary of the highest matched Apple GPU family, for logs/UI.
    public let gpuFamilyDescription: String

    /// Probes `device`: ``supportsApple9`` from `device.supportsFamily(.apple9)`,
    /// and — when the family bit is set — ``use64BitAtomics`` from the
    /// ``verify64BitAtomics(device:)`` runtime probe (cached per device, see
    /// ``cached64BitAtomicsSupport(device:)``). An explicit `use64BitAtomics`
    /// argument wins over both, in either direction.
    ///
    /// - Note: the probe compiles a kernel and waits on a command buffer, so the
    ///   first initialization per device costs a few milliseconds. Later ones
    ///   read the cache.
    public init(device: MTLDevice, use64BitAtomics: Bool? = nil) {
        let supportsApple9 = device.supportsFamily(.apple9)
        self.supportsApple9 = supportsApple9
        self.use64BitAtomics = use64BitAtomics ?? (supportsApple9 && Self.cached64BitAtomicsSupport(device: device))
        useIndirectDispatch = supportsApple9
        gpuFamilyDescription = Self.familyDescription(device: device)
    }

    /// ``verify64BitAtomics(device:)``, run at most once per `MTLDevice`
    /// (`registryID`-keyed) for the process's lifetime. The probe commits a
    /// command buffer and blocks on it, so re-running it on every rasteriser
    /// init would be a visible per-instance stall.
    public static func cached64BitAtomicsSupport(device: MTLDevice) -> Bool {
        let key = device.registryID
        return probeCacheLock.withLock {
            if let cached = probeCache[key] { return cached }
            let result = verify64BitAtomics(device: device)
            probeCache[key] = result
            return result
        }
    }

    private nonisolated(unsafe) static var probeCache: [UInt64: Bool] = [:]
    private static let probeCacheLock = NSLock()

    private static func familyDescription(device: MTLDevice) -> String {
        let candidatesHighestFirst: [(MTLGPUFamily, String)] = [
            (.apple9, "Apple9"),
            (.apple8, "Apple8"),
            (.apple7, "Apple7"),
            (.apple6, "Apple6"),
            (.apple5, "Apple5"),
            (.apple4, "Apple4"),
            (.apple3, "Apple3"),
            (.mac2, "Mac2"),
        ]
        // Families are cumulative (an Apple9 device also reports Apple8/.../Mac2),
        // so the first match scanning highest-to-lowest is the true tier.
        return candidatesHighestFirst.first { device.supportsFamily($0.0) }?.1 ?? "Unknown"
    }

    /// Compiles and dispatches the probe kernel (`probeAtomicULongMax` in
    /// `Pipelines/Probe/Shaders.metal`) against a handful of known values and
    /// checks the resulting atomic max, rather than trusting `supportsFamily`
    /// alone — a runtime probe catches drivers/hardware that reject 64-bit
    /// buffer atomics despite reporting the feature. Never throws: any
    /// compile, allocation, or dispatch failure is reported as `false`.
    public static func verify64BitAtomics(device: MTLDevice) -> Bool {
        let inputs: [UInt64] = [3, 42, 17, 4_294_967_296, 9, 4_294_967_295]
        let expected = inputs.max() ?? 0

        do {
            let url = PointRasteriserResources.pipelinesURL
                .appendingPathComponent("Probe")
                .appendingPathComponent("Shaders.metal")
            // Satin's compiler expands the `#include "../PointRasteriserTypes.h"`
            // the probe file carries; `makeLibrary(source:)` has no include path.
            let source = try MetalFileCompiler(watch: false).parse(url)

            let options = MTLCompileOptions()
            options.languageVersion = .version3_1
            let library = try device.makeLibrary(source: source, options: options)
            guard let function = library.makeFunction(name: "probeAtomicULongMax") else {
                return false
            }
            let pipeline = try device.makeComputePipelineState(function: function)

            guard
                let resultBuffer = device.makeBuffer(length: MemoryLayout<UInt64>.stride, options: .storageModeShared),
                let inputsBuffer = device.makeBuffer(bytes: inputs, length: MemoryLayout<UInt64>.stride * inputs.count, options: .storageModeShared),
                let commandQueue = device.makeCommandQueue(),
                let commandBuffer = commandQueue.makeCommandBuffer(),
                let encoder = commandBuffer.makeComputeCommandEncoder()
            else {
                return false
            }

            resultBuffer.contents().storeBytes(of: UInt64(0), as: UInt64.self)
            var count = UInt32(inputs.count)

            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(resultBuffer, offset: 0, index: 0)
            encoder.setBuffer(inputsBuffer, offset: 0, index: 1)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 2)

            let width = min(inputs.count, pipeline.maxTotalThreadsPerThreadgroup)
            let threadsPerThreadgroup = MTLSize(width: width, height: 1, depth: 1)
            let threadgroups = MTLSize(width: (inputs.count + width - 1) / width, height: 1, depth: 1)
            encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()

            if commandBuffer.error != nil {
                return false
            }

            let observed = resultBuffer.contents().load(as: UInt64.self)
            return observed == expected
        } catch {
            return false
        }
    }
}
