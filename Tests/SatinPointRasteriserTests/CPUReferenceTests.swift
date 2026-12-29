import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinPointRasteriser

// Whole frames compared with an independent CPU model of the point passes.
//
// The other image tests compare one GPU path with another, which cannot see a
// mistake both paths share. Here the expected image is computed on the CPU from
// the packed data alone: decode each point at the precision the LOD select
// would choose, project it through `projection · view · model · file.world`,
// keep the front-most depth per pixel, and either take that point's colour
// (nearest mode) or average every point within the depth tolerance of it
// (high-quality average).
//
// The model is exact only for the configuration in `referenceConfiguration`:
// one-pixel points, no CLOD thinning, no culling, no rejection or hole fill.
//
// The reference and the shaders do the same arithmetic, but not bit for bit:
// the GPU may fuse a multiply-add or divide by a reciprocal. A point sitting on
// a pixel boundary, or two points in one pixel at almost the same depth, can
// therefore resolve differently for reasons that are not bugs. Rather than
// loosen the comparison, `ReferenceFixture.settle` removes those points from
// the fixture, so every remaining pixel has one right answer.

// MARK: - CPU model

private struct ProjectedPoint {
    var pointIndex: Int
    /// Row-major index into the frame, row 0 at the top.
    var pixelIndex: Int
    /// Continuous pixel position before truncation, y up.
    var pixelPosition: SIMD2<Float>
    var ndcZ: Float
    var depth: UInt32
}

private enum CPUReference {
    /// The precision the LOD select picks for a batch: 0 = 30 bits, 1 = 20,
    /// 2 and above = 10. Mirrors `pixelSizeOnScreen` in Common.metal.
    static func precisionLevel(
        batch: RasterBatch, world: simd_float4x4,
        viewMatrix: simd_float4x4, projectionMatrix: simd_float4x4, size: Int
    ) -> Int {
        let lo = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
        let hi = SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ)
        let viewCenter = viewMatrix * world * SIMD4<Float>((lo + hi) * 0.5, 1)
        let viewEdge = viewCenter + SIMD4<Float>(simd_distance(lo, hi), 0, 0, 0)
        let projCenter = projectionMatrix * viewCenter
        let projEdge = projectionMatrix * viewEdge
        let center = SIMD2<Float>(projCenter.x, projCenter.y) / max(abs(projCenter.w), 0.000001)
        let edge = SIMD2<Float>(projEdge.x, projEdge.y) / max(abs(projEdge.w), 0.000001)
        let pixelSize = simd_distance(Float(size) * (edge + 1) * 0.5, Float(size) * (center + 1) * 0.5)
        if pixelSize < 100 { return 4 }
        if pixelSize < 200 { return 3 }
        if pixelSize < 500 { return 2 }
        if pixelSize < 10000 { return 1 }
        return 0
    }

    static func decodePoint(_ index: Int, batch: RasterBatch, packed: PackedPointCloud, level: Int) -> SIMD3<Float> {
        let lo = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
        let size = simd_max(SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ) - lo, SIMD3<Float>(repeating: 0.000001))
        func field(_ word: UInt32, _ axis: UInt32) -> UInt32 { (word >> (axis * 10)) & 1023 }
        let low = packed.xyzLow[index], med = packed.xyzMed[index], high = packed.xyzHigh[index]
        var steps = SIMD3<Float>.zero
        var scale: Float = 1024
        for axis in 0 ..< 3 {
            let a = UInt32(axis)
            switch level {
            case 0:
                steps[axis] = Float((field(low, a) << 20) | (field(med, a) << 10) | field(high, a))
                scale = 1_073_741_824
            case 1:
                steps[axis] = Float((field(low, a) << 10) | field(med, a))
                scale = 1_048_576
            default:
                steps[axis] = Float(field(low, a))
                scale = 1024
            }
        }
        return steps * (size / scale) + lo
    }

    /// Every point of `packed` that lands inside a `size`×`size` frame.
    static func projectedPoints(
        packed: PackedPointCloud, size: Int,
        viewMatrix: simd_float4x4, projectionMatrix: simd_float4x4, modelMatrix: simd_float4x4
    ) -> [ProjectedPoint] {
        var projected: [ProjectedPoint] = []
        for batch in packed.batches {
            let world = modelMatrix * packed.files[Int(batch.fileIndex)].world
            let transform = projectionMatrix * viewMatrix * world
            let level = precisionLevel(batch: batch, world: world, viewMatrix: viewMatrix, projectionMatrix: projectionMatrix, size: size)
            for local in 0 ..< Int(batch.numPoints) {
                let index = Int(batch.firstPoint) + local
                let clip = transform * SIMD4<Float>(decodePoint(index, batch: batch, packed: packed, level: level), 1)
                if clip.w <= 0 { continue }
                let ndc = SIMD3<Float>(clip.x, clip.y, clip.z) / clip.w
                if ndc.x < -1 || ndc.x > 1 || ndc.y < -1 || ndc.y > 1 || ndc.z < 0 || ndc.z > 1 { continue }
                let position = (SIMD2<Float>(ndc.x, ndc.y) * 0.5 + 0.5) * Float(size)
                let x = Int(position.x), y = Int(position.y)
                if x < 0 || x >= size || y < 0 || y >= size { continue }
                projected.append(ProjectedPoint(
                    pointIndex: index,
                    pixelIndex: (size - 1 - y) * size + x,
                    pixelPosition: position,
                    ndcZ: ndc.z,
                    depth: UInt32(min(max(ndc.z, 0), 1) * Float(UInt32.max - 1))
                ))
            }
        }
        return projected
    }

    /// Nearest mode: the index of each pixel's front-most point, `nil` where empty.
    static func nearest(_ projected: [ProjectedPoint], size: Int) -> [Int?] {
        var depths = [UInt32](repeating: 0, count: size * size)
        var winners = [Int?](repeating: nil, count: size * size)
        for point in projected where point.depth > depths[point.pixelIndex] || winners[point.pixelIndex] == nil {
            depths[point.pixelIndex] = point.depth
            winners[point.pixelIndex] = point.pointIndex
        }
        return winners
    }

    /// High-quality average: per pixel, the colour sum and count of every point
    /// within `depthTolerance` of the front-most depth.
    static func average(
        _ projected: [ProjectedPoint], packed: PackedPointCloud, size: Int, depthTolerance: Float
    ) -> (sums: [SIMD3<Float>], counts: [Int]) {
        var depths = [UInt32](repeating: 0, count: size * size)
        for point in projected { depths[point.pixelIndex] = max(depths[point.pixelIndex], point.depth) }
        var sums = [SIMD3<Float>](repeating: .zero, count: size * size)
        var counts = [Int](repeating: 0, count: size * size)
        for point in projected {
            let front = depths[point.pixelIndex]
            if front == 0 { continue }
            if point.ndcZ < Float(front) / Float(UInt32.max - 1) * (1 - depthTolerance) { continue }
            let color = packed.colors[point.pointIndex]
            sums[point.pixelIndex] += SIMD3<Float>(Float(color & 0xff), Float((color >> 8) & 0xff), Float((color >> 16) & 0xff))
            counts[point.pixelIndex] += 1
        }
        return (sums, counts)
    }
}

// MARK: - Fixtures

/// Deterministic uniform values in `[0, 1)` (SplitMix64).
private struct SeededGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func nextUnit() -> Float {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Float(z >> 40) / Float(1 << 24)
    }

    mutating func next(in range: ClosedRange<Float>) -> Float {
        range.lowerBound + (range.upperBound - range.lowerBound) * nextUnit()
    }
}

private enum ReferenceFixture {
    /// Distance, in pixels, a point must keep from every pixel boundary.
    static let pixelMargin: Float = 0.1
    /// Relative depth difference below which two values count as the same.
    static let depthMargin: Float = 1e-4

    /// Packs `positions`, dropping points until none of the remainder can
    /// resolve differently on the GPU and the CPU for this view. Dropping a
    /// point can move a batch's bounds and so re-quantise its neighbours, which
    /// is why this repacks and rechecks until nothing more is dropped.
    static func settle(
        positions: [SIMD3<Float>], colors: [SIMD4<Float>], pointsPerBatch: Int, size: Int,
        camera: Camera, modelMatrix: simd_float4x4 = matrix_identity_float4x4, depthTolerance: Float? = nil
    ) throws -> PackedPointCloud {
        var positions = positions
        var colors = colors
        for _ in 0 ..< 32 {
            let packed = PointCloudPacker.pack(positions: positions, colors: colors, pointsPerBatch: pointsPerBatch)
            let projected = CPUReference.projectedPoints(
                packed: packed, size: size,
                viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, modelMatrix: modelMatrix
            )
            var dropped = Set<Int>()
            var frontDepth: [Int: Float] = [:]
            for point in projected {
                let fraction = point.pixelPosition - point.pixelPosition.rounded(.down)
                if simd_reduce_min(fraction) < pixelMargin || simd_reduce_max(fraction) > 1 - pixelMargin {
                    dropped.insert(Int(packed.sourceIndices[point.pointIndex]))
                } else {
                    frontDepth[point.pixelIndex] = max(frontDepth[point.pixelIndex] ?? 0, point.ndcZ)
                }
            }
            for point in projected {
                let source = Int(packed.sourceIndices[point.pointIndex])
                guard !dropped.contains(source), let front = frontDepth[point.pixelIndex], point.ndcZ < front else { continue }
                if point.ndcZ > front * (1 - depthMargin) {
                    dropped.insert(source)
                } else if let depthTolerance, abs(point.ndcZ - front * (1 - depthTolerance)) < front * depthMargin {
                    dropped.insert(source)
                }
            }
            if dropped.isEmpty { return packed }
            let kept = positions.indices.filter { !dropped.contains($0) }
            positions = kept.map { positions[$0] }
            colors = kept.map { colors[$0] }
        }
        Issue.record("fixture did not settle")
        throw FixtureError.unsettled
    }

    enum FixtureError: Error { case unsettled }
}

/// One-pixel points, no thinning, no culling: what the CPU model covers.
private func referenceConfiguration(
    mode: RenderMode, depthTolerance: Float = 0.01, backgroundColor: SIMD4<Float>
) -> PointRasteriserConfiguration {
    PointRasteriserConfiguration(
        renderMode: mode,
        depthTolerance: depthTolerance,
        backgroundColor: backgroundColor,
        enableFrustumCulling: false,
        enableCLOD: false,
        enableLODDither: false,
        holeFillIterations: 0,
        pointSizing: .screenSpace(pixels: 1)
    )
}

/// Renders `cloud` and returns the output texture as RGBA8, row 0 at the top.
private func renderRGBA(
    context: Context, cloud: PointRasteriserPointCloud, camera: Camera, size: Int,
    configuration: PointRasteriserConfiguration, use64BitAtomics: Bool? = nil
) throws -> [UInt8] {
    let rasteriser = PointRasteriser(context: context, use64BitAtomics: use64BitAtomics)
    rasteriser.setup()
    rasteriser.configuration = configuration
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(size), Float(size)), scaleFactor: 1)

    // A few frames absorb first-frame pipeline compilation.
    for _ in 0 ..< 3 {
        let frame = try #require(context.commandQueue.makeCommandBuffer())
        rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, Float(size), Float(size)), index: 0)
        try rasteriser.encode(frame)
        frame.commit()
        frame.waitUntilCompleted()
    }
    let output = try #require(rasteriser.outputTexture, "rasteriser produced no output texture")

    let bytesPerRow = size * 4
    let staging = try #require(context.device.makeBuffer(length: bytesPerRow * size, options: .storageModeShared))
    let commandBuffer = try #require(context.commandQueue.makeCommandBuffer())
    let blit = try #require(commandBuffer.makeBlitCommandEncoder())
    blit.copy(
        from: output, sourceSlice: 0, sourceLevel: 0,
        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: size, height: size, depth: 1),
        to: staging, destinationOffset: 0, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * size
    )
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    return Array(UnsafeBufferPointer(start: staging.contents().bindMemory(to: UInt8.self, capacity: bytesPerRow * size), count: bytesPerRow * size))
}

/// A slot-pool cloud holding `packed`, one batch per slot, as a streaming
/// source would fill it.
private func poolCloud(context: Context, packed: PackedPointCloud, direct: Bool) throws -> PointRasteriserPointCloud {
    func data<T>(_ array: [T]) -> Data { array.withUnsafeBytes { Data($0) } }
    let cloud = PointRasteriserPointCloud(
        context: context, slotCapacity: packed.batchCount + 3,
        pointsPerBatch: Int(packed.batches.map(\.numPoints).max() ?? 1),
        files: packed.files, rasterisesDirectly: direct
    )
    try cloud.addBatches(
        positionsXYZLow: data(packed.xyzLow), positionsXYZMed: data(packed.xyzMed), positionsXYZHigh: data(packed.xyzHigh),
        colors: data(packed.colors), levels: Data(packed.levels), batches: packed.batches
    )
    return cloud
}

private func colorBytes(_ color: UInt32) -> [UInt8] {
    [UInt8(color & 0xff), UInt8((color >> 8) & 0xff), UInt8((color >> 16) & 0xff), 255]
}

/// Pixels whose rendered colour is not the nearest-mode reference's.
private func nearestMismatches(
    rendered: [UInt8], winners: [Int?], packed: PackedPointCloud, size: Int, background: [UInt8]
) -> (count: Int, sample: String) {
    var count = 0
    var sample: [String] = []
    for pixel in 0 ..< size * size {
        let actual = Array(rendered[pixel * 4 ..< pixel * 4 + 4])
        let expected = winners[pixel].map { colorBytes(packed.colors[$0]) } ?? background
        if actual != expected {
            count += 1
            if sample.count < 5 { sample.append("(\(pixel % size), \(pixel / size)): \(actual) vs \(expected)") }
        }
    }
    return (count, sample.joined(separator: "; "))
}

// MARK: - Whole frames

/// How the points reach the rasteriser. The image must not depend on it.
enum CloudKind: Sendable, CustomTestStringConvertible {
    case wholesale, pool, directPool

    var testDescription: String {
        switch self {
        case .wholesale: "wholesale cloud"
        case .pool: "slot pool, LOD set"
        case .directPool: "slot pool, direct"
        }
    }

    fileprivate func makeCloud(context: Context, packed: PackedPointCloud) throws -> PointRasteriserPointCloud {
        switch self {
        case .wholesale: PointRasteriserPointCloud(context: context, packed: packed)
        case .pool: try poolCloud(context: context, packed: packed, direct: false)
        case .directPool: try poolCloud(context: context, packed: packed, direct: true)
        }
    }
}

private let frameSize = 128
private let background = SIMD4<Float>(0.2, 0.4, 0.6, 1)
private let backgroundBytes: [UInt8] = [51, 102, 153, 0]

private func makeContext() throws -> Context {
    let device = try #require(MTLCreateSystemDefaultDevice(), "test requires a Metal device")
    return Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
}

private func obliqueCamera(_ context: Context) -> PerspectiveCamera {
    let camera = PerspectiveCamera(context: context, position: [0.5, 0.4, 2.4], near: 0.1, far: 100, fov: 45)
    camera.aspect = 1
    camera.lookAt(target: .zero)
    return camera
}

/// Random points filling a unit cube, randomly coloured, in several batches.
private func cubePoints() -> (positions: [SIMD3<Float>], colors: [SIMD4<Float>]) {
    var generator = SeededGenerator(seed: 0x5A71)
    var positions: [SIMD3<Float>] = []
    var colors: [SIMD4<Float>] = []
    for _ in 0 ..< 6000 {
        positions.append(SIMD3<Float>(generator.next(in: -0.5 ... 0.5), generator.next(in: -0.5 ... 0.5), generator.next(in: -0.5 ... 0.5)))
        colors.append(SIMD4<Float>(generator.nextUnit(), generator.nextUnit(), generator.nextUnit(), 1))
    }
    return (positions, colors)
}

@Test(arguments: [CloudKind.wholesale, .pool, .directPool])
func nearestPointFrameMatchesCPUReference(_ kind: CloudKind) throws {
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = try makeContext()
    let camera = obliqueCamera(context)
    let points = cubePoints()
    let packed = try ReferenceFixture.settle(positions: points.positions, colors: points.colors, pointsPerBatch: 512, size: frameSize, camera: camera)
    #expect(packed.batchCount > 4, "fixture should span several batches")

    let projected = CPUReference.projectedPoints(
        packed: packed, size: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, modelMatrix: matrix_identity_float4x4
    )
    let winners = CPUReference.nearest(projected, size: frameSize)
    let covered = winners.compactMap { $0 }.count
    #expect(covered > 1500, "fixture should cover a good part of the frame, got \(covered) pixels")
    #expect(covered < projected.count, "fixture should have points hidden behind others")

    // Both winner routes: the single 64-bit pass where the device has it, and
    // the portable depth-then-index pair.
    for use64BitAtomics in [nil, false] as [Bool?] {
        let rendered = try renderRGBA(
            context: context, cloud: try kind.makeCloud(context: context, packed: packed), camera: camera, size: frameSize,
            configuration: referenceConfiguration(mode: .nearestPoint, backgroundColor: background),
            use64BitAtomics: use64BitAtomics
        )
        let diff = nearestMismatches(rendered: rendered, winners: winners, packed: packed, size: frameSize, background: backgroundBytes)
        #expect(diff.count == 0, "GPU (64-bit atomics: \(String(describing: use64BitAtomics))) vs reference differs at \(diff.count) pixels: \(diff.sample)")
    }
}

/// Picking returns the pack-order index of the point the reference says is in
/// front at that pixel, whichever way the cloud is drawn.
@Test(arguments: [CloudKind.wholesale, .pool, .directPool])
func pickReturnsTheReferenceWinner(_ kind: CloudKind) throws {
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = try makeContext()
    let camera = obliqueCamera(context)
    let points = cubePoints()
    let packed = try ReferenceFixture.settle(positions: points.positions, colors: points.colors, pointsPerBatch: 512, size: frameSize, camera: camera)
    let projected = CPUReference.projectedPoints(
        packed: packed, size: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, modelMatrix: matrix_identity_float4x4
    )
    let winners = CPUReference.nearest(projected, size: frameSize)

    let cloud = try kind.makeCloud(context: context, packed: packed)
    let rasteriser = PointRasteriser(context: context)
    rasteriser.setup()
    rasteriser.configuration = referenceConfiguration(mode: .highQualityAverage, backgroundColor: background)
    rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(frameSize), Float(frameSize)), scaleFactor: 1)
    let frame = try #require(context.commandQueue.makeCommandBuffer())
    rasteriser.update(renderContext: context, camera: camera, viewport: simd_float4(0, 0, Float(frameSize), Float(frameSize)), index: 0)
    try rasteriser.encode(frame)
    frame.commit()
    frame.waitUntilCompleted()

    // A pool cloud numbers its points by slot, one batch per slot here.
    let slotWidth = Int(packed.batches.map(\.numPoints).max() ?? 1)
    func cloudIndex(ofPacked index: Int) -> UInt32 {
        guard cloud.isSlotPool, let batch = packed.batches.firstIndex(where: { index >= Int($0.firstPoint) && index < Int($0.firstPoint + $0.numPoints) }) else {
            return UInt32(index)
        }
        return UInt32(batch * slotWidth + index - Int(packed.batches[batch].firstPoint))
    }

    var checked = 0
    var wrong: [String] = []
    for pixel in stride(from: 0, to: frameSize * frameSize, by: 97) {
        let x = pixel % frameSize, y = pixel / frameSize
        let ndc = SIMD2<Float>((Float(x) + 0.5) / Float(frameSize) * 2 - 1, 1 - (Float(y) + 0.5) / Float(frameSize) * 2)
        let picked = try rasteriser.pickPointIndex(atNDC: ndc, in: cloud, camera: camera, searchRadius: 0)
        let expected = winners[pixel].map(cloudIndex(ofPacked:))
        checked += expected == nil ? 0 : 1
        if picked != expected, wrong.count < 5 { wrong.append("(\(x), \(y)): \(String(describing: picked)) vs \(String(describing: expected))") }
    }
    #expect(checked > 20, "the sampled pixels should include covered ones, got \(checked)")
    #expect(wrong.isEmpty, "pick disagrees with the reference: \(wrong.joined(separator: "; "))")
}

/// Rotated, moved and scaled through the cloud's own transform, so the model
/// matrix is part of what is checked.
@Test(arguments: [CloudKind.wholesale, .pool, .directPool])
func highQualityAverageFrameMatchesCPUReference(_ kind: CloudKind) throws {
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = try makeContext()
    let camera = obliqueCamera(context)
    // Wide enough that many pixels average several points, narrow enough that
    // others reject the points behind the front one.
    let depthTolerance: Float = 0.05

    let position = SIMD3<Float>(0.15, -0.1, 0.2)
    let orientation = simd_quatf(angle: 0.6, axis: simd_normalize(SIMD3<Float>(0.3, 1, 0.2)))
    let scale = SIMD3<Float>(repeating: 0.7)
    var translation = matrix_identity_float4x4
    translation.columns.3 = SIMD4<Float>(position, 1)
    let modelMatrix = translation * simd_float4x4(orientation) * simd_float4x4(diagonal: SIMD4<Float>(scale, 1))

    let points = cubePoints()
    let packed = try ReferenceFixture.settle(
        positions: points.positions, colors: points.colors, pointsPerBatch: 512, size: frameSize,
        camera: camera, modelMatrix: modelMatrix, depthTolerance: depthTolerance
    )
    let projected = CPUReference.projectedPoints(
        packed: packed, size: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, modelMatrix: modelMatrix
    )
    let reference = CPUReference.average(projected, packed: packed, size: frameSize, depthTolerance: depthTolerance)
    #expect(reference.counts.filter { $0 > 1 }.count > 200, "fixture should average several points in many pixels")
    #expect(reference.counts.reduce(0, +) < projected.count, "fixture should have points rejected by the depth tolerance")

    let cloud = try kind.makeCloud(context: context, packed: packed)
    cloud.position = position
    cloud.orientation = orientation
    cloud.scale = scale
    #expect(simd_almost_equal_elements(cloud.worldMatrix, modelMatrix, 1e-6), "the test's model matrix should be the cloud's")
    let rendered = try renderRGBA(
        context: context, cloud: cloud, camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .highQualityAverage, depthTolerance: depthTolerance, backgroundColor: background)
    )

    var wrong = 0
    var sample: [String] = []
    for pixel in 0 ..< frameSize * frameSize {
        let actual = Array(rendered[pixel * 4 ..< pixel * 4 + 4])
        let count = reference.counts[pixel]
        var matches: Bool
        let expectedText: String
        if count == 0 {
            matches = actual == backgroundBytes
            expectedText = "\(backgroundBytes)"
        } else {
            // The resolve divides in float and the texture rounds to 8 bits, so
            // allow the last bit.
            let mean = reference.sums[pixel] / Float(count)
            matches = actual[3] == 255
            for channel in 0 ..< 3 where abs(Float(actual[channel]) - mean[channel]) > 1 { matches = false }
            expectedText = "\(mean) from \(count) points"
        }
        if !matches {
            wrong += 1
            if sample.count < 5 { sample.append("(\(pixel % frameSize), \(pixel / frameSize)): \(actual) vs \(expectedText)") }
        }
    }
    #expect(wrong == 0, "GPU vs reference differs at \(wrong) pixels: \(sample.joined(separator: "; "))")
}

// MARK: - Precision levels

// A batch keeps each coordinate as three 10-bit words, and the LOD select reads
// one, two or all three depending on how large the batch is on screen. Each
// case below views one 100×100×1 batch at a distance that selects one of those
// paths, close enough that dropping the finest word it should read would move
// points by more than a pixel.

private let slabMin = SIMD3<Float>(0, 0, 0)
private let slabMax = SIMD3<Float>(100, 100, 1)

struct PrecisionCase: Sendable, CustomTestStringConvertible {
    /// The level the select should choose: 0 = 30 bits, 1 = 20, 2+ = 10.
    let level: Int
    let bits: Int
    /// Centre of the patch of points, clear of the slab centre so that every
    /// stored word varies.
    let patchCentre: SIMD2<Float>
    /// Camera height above the patch; sets how large the slab is on screen.
    let distance: Float

    var testDescription: String { "\(bits)-bit decode" }
}

private let precisionCases = [
    PrecisionCase(level: 0, bits: 30, patchCentre: SIMD2<Float>(3.2, 6.1), distance: 0.005),
    PrecisionCase(level: 1, bits: 20, patchCentre: SIMD2<Float>(30, 60), distance: 10),
    PrecisionCase(level: 2, bits: 10, patchCentre: SIMD2<Float>(45, 55), distance: 60),
]

@Test(arguments: precisionCases)
func decodeMatchesSourceAndCPUReference(_ testCase: PrecisionCase) throws {
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = try makeContext()
    let distance = testCase.distance
    let patchCentre = SIMD3<Float>(testCase.patchCentre.x, testCase.patchCentre.y, 0.5)

    let camera = PerspectiveCamera(context: context, position: patchCentre + SIMD3<Float>(0, 0, distance), near: distance / 10, far: distance * 10, fov: 45)
    camera.aspect = 1
    camera.lookAt(target: patchCentre)

    var generator = SeededGenerator(seed: 0xDEC0DE &+ UInt64(testCase.bits))
    var positions: [SIMD3<Float>] = []
    // Corner points pin the batch's bounds to the slab.
    for corner in 0 ..< 8 {
        positions.append(SIMD3<Float>(
            corner & 1 == 0 ? slabMin.x : slabMax.x,
            corner & 2 == 0 ? slabMin.y : slabMax.y,
            corner & 4 == 0 ? slabMin.z : slabMax.z
        ))
    }
    let halfExtent = SIMD3<Float>(0.25 * distance, 0.25 * distance, min(0.2 * distance, 0.3))
    for _ in 0 ..< 1500 {
        positions.append(patchCentre + halfExtent * SIMD3<Float>(generator.next(in: -1 ... 1), generator.next(in: -1 ... 1), generator.next(in: -1 ... 1)))
    }
    let colors = positions.map { _ in SIMD4<Float>(generator.nextUnit(), generator.nextUnit(), generator.nextUnit(), 1) }

    let packed = try ReferenceFixture.settle(positions: positions, colors: colors, pointsPerBatch: 4096, size: frameSize, camera: camera)
    #expect(packed.batchCount == 1)
    let batch = packed.batches[0]
    #expect(SIMD3<Float>(batch.minX, batch.minY, batch.minZ) == slabMin)
    #expect(SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ) == slabMax)

    let level = CPUReference.precisionLevel(
        batch: batch, world: packed.files[0].world,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, size: frameSize
    )
    #expect(min(level, 2) == testCase.level, "view selects precision level \(level), expected \(testCase.level)")

    // Decoding truncates, so a point comes back at most one step below where it
    // was put. Float32 cannot resolve a 30-bit step across a 100-unit batch,
    // hence the floor on the step.
    let step = simd_max((slabMax - slabMin) / Float(1 << testCase.bits), SIMD3<Float>(repeating: 2e-5))
    var worst = SIMD3<Float>.zero
    for index in 0 ..< packed.pointCount {
        worst = simd_max(worst, abs(CPUReference.decodePoint(index, batch: batch, packed: packed, level: level) - packed.orderedPositions[index]))
    }
    #expect(all(worst .<= step), "decoded positions are off by up to \(worst), step is \(step)")
    if testCase.bits < 30 {
        // And no better than the precision claimed, or the view is not
        // exercising this path.
        #expect(worst.x > step.x / 4 && worst.y > step.y / 4, "decode error \(worst) is too small for a \(testCase.bits)-bit step \(step)")
    }
    // The view must be close enough that the finest word matters: the step of
    // the next-coarser precision spans more than a pixel.
    if testCase.bits > 10 {
        let pixelsPerUnit = Float(frameSize) * 0.5 * camera.projectionMatrix[1][1] / distance
        let coarserStep = (slabMax.x - slabMin.x) / Float(1 << (testCase.bits - 10))
        #expect(coarserStep * pixelsPerUnit > 1, "a \(testCase.bits - 10)-bit decode would be indistinguishable in this view")
    }

    let projected = CPUReference.projectedPoints(
        packed: packed, size: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix, modelMatrix: matrix_identity_float4x4
    )
    let winners = CPUReference.nearest(projected, size: frameSize)
    #expect(winners.compactMap { $0 }.count > 300, "patch should cover many pixels")

    let rendered = try renderRGBA(
        context: context, cloud: PointRasteriserPointCloud(context: context, packed: packed), camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .nearestPoint, backgroundColor: background)
    )
    let diff = nearestMismatches(rendered: rendered, winners: winners, packed: packed, size: frameSize, background: backgroundBytes)
    #expect(diff.count == 0, "GPU vs reference differs at \(diff.count) pixels: \(diff.sample)")

    // The direct path decodes in its own kernels. With a depth tolerance of
    // zero the average of a pixel is its front-most point, so the same
    // reference checks it.
    let direct = try renderRGBA(
        context: context, cloud: try poolCloud(context: context, packed: packed, direct: true), camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .highQualityAverage, depthTolerance: 0, backgroundColor: background)
    )
    let directDiff = nearestMismatches(rendered: direct, winners: winners, packed: packed, size: frameSize, background: backgroundBytes)
    #expect(directDiff.count == 0, "direct path vs reference differs at \(directDiff.count) pixels: \(directDiff.sample)")
}

// MARK: - Direct path against the LOD-set path

/// With thinning, dither, culling and multi-pixel splats on, the CPU model no
/// longer applies — but the two routes run the same keep-test on the same
/// points, so their frames must be identical.
@Test func directPathMatchesLODSetPathWithShippingDefaults() throws {
    gpuTestLock.lock(); defer { gpuTestLock.unlock() }
    let context = try makeContext()
    let points = cubePoints()
    let packed = PointCloudPacker.pack(positions: points.positions, colors: points.colors, pointsPerBatch: 512)

    for position in [SIMD3<Float>(0.5, 0.4, 2.4), SIMD3<Float>(0.2, 0.1, 0.9), SIMD3<Float>(3, 2, 14)] {
        let camera = PerspectiveCamera(context: context, position: position, near: 0.05, far: 100, fov: 45)
        camera.aspect = 1
        camera.lookAt(target: [0.2, 0, 0])
        var configuration = PointRasteriserConfiguration()
        configuration.backgroundColor = background
        let viaLODSet = try renderRGBA(
            context: context, cloud: try poolCloud(context: context, packed: packed, direct: false),
            camera: camera, size: frameSize, configuration: configuration
        )
        let direct = try renderRGBA(
            context: context, cloud: try poolCloud(context: context, packed: packed, direct: true),
            camera: camera, size: frameSize, configuration: configuration
        )
        var covered = 0
        var differing = 0
        for pixel in 0 ..< frameSize * frameSize {
            if viaLODSet[pixel * 4 + 3] != 0 { covered += 1 }
            if viaLODSet[pixel * 4 ..< pixel * 4 + 4] != direct[pixel * 4 ..< pixel * 4 + 4] { differing += 1 }
        }
        #expect(covered > 50, "view from \(position) should draw something, covered \(covered) pixels")
        #expect(differing == 0, "view from \(position): \(differing) pixels differ between the two paths")
    }
}
