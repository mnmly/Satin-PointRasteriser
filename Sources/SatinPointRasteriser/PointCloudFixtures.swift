import Foundation
import simd

/// Synthetic point clouds for tests, examples, and benchmarks. Packed through
/// the production ``PointCloudPacker``, so a fixture exercises the same Morton /
/// quantize / LOD path as real data.
public enum PointCloudFixtures {
    /// A `pointsPerAxis`³ grid of points spanning `[-0.5, 0.5]` per axis, colored by
    /// normalized position. Handy fixture for tests and example apps.
    public static func cubeGrid(pointsPerAxis: Int = 24) -> PackedPointCloud {
        let count = max(pointsPerAxis, 2)
        var positions: [SIMD3<Float>] = []
        var colors: [SIMD4<Float>] = []
        positions.reserveCapacity(count * count * count)
        colors.reserveCapacity(count * count * count)

        for z in 0 ..< count {
            for y in 0 ..< count {
                for x in 0 ..< count {
                    let fx = Float(x) / Float(count - 1)
                    let fy = Float(y) / Float(count - 1)
                    let fz = Float(z) / Float(count - 1)
                    positions.append(SIMD3<Float>(fx - 0.5, fy - 0.5, fz - 0.5))
                    colors.append(SIMD4<Float>(fx, fy, fz, 1.0))
                }
            }
        }

        return PointCloudPacker.pack(positions: positions, colors: colors)
    }
}
