import Foundation
import Metal
import Satin
import SatinPointRasteriser
import Testing

// 0.2.0: `addBatches` reports data-dependent failures as `SlotPoolError` instead
// of trapping. The point of the change is that a streaming producer handing over
// a delta the pool cannot take is a *runtime condition*, not a bug in the caller
// — and, critically, that a rejected call leaves the pool untouched so the caller
// can free slots and retry.

/// Serializes these GPU-touching tests (each allocates a Metal context + pool).
nonisolated(unsafe) private let slotPoolTestLock = NSLock()

private func pool(_ device: MTLDevice, slotCapacity: Int, pointsPerBatch: Int) -> PointRasteriserPointCloud {
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    return PointRasteriserPointCloud(
        context: context, slotCapacity: slotCapacity, pointsPerBatch: pointsPerBatch, label: "SlotPoolErrorTests"
    )
}

/// Blobs sized exactly for `points` points, plus one batch describing all of them.
private func payload(points: Int) -> (low: Data, med: Data, high: Data, colors: Data, levels: Data, batches: [RasterBatch]) {
    (
        Data(count: points * 4), Data(count: points * 4), Data(count: points * 4),
        Data(count: points * 4), Data(count: points),
        [RasterBatch(min: .zero, max: .one, numPoints: UInt32(points), firstPoint: 0)]
    )
}

@Test func addBatchesThrowsWhenTheFreeListIsTooShort() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    slotPoolTestLock.lock(); defer { slotPoolTestLock.unlock() }
    let cloud = pool(device, slotCapacity: 2, pointsPerBatch: 128)
    let p = payload(points: 100)
    let three = (0 ..< 3).map { RasterBatch(min: .zero, max: .one, numPoints: 100, firstPoint: UInt32($0 * 100)) }
    let big = payload(points: 300)

    #expect(throws: SlotPoolError.insufficientFreeSlots(needed: 3, free: 2)) {
        try cloud.addBatches(
            positionsXYZLow: big.low, positionsXYZMed: big.med, positionsXYZHigh: big.high,
            colors: big.colors, levels: big.levels, batches: three
        )
    }
    // Nothing was consumed — the retry after freeing space still has both slots.
    #expect(cloud.freeSlotCount == 2, "a rejected call must not consume slots")
    #expect(cloud.residentBatchCount == 0)
    #expect(cloud.residentPointCount == 0)

    // Two fit; the third then fails against the now-empty free list.
    _ = try cloud.addBatches(
        positionsXYZLow: big.low, positionsXYZMed: big.med, positionsXYZHigh: big.high,
        colors: big.colors, levels: big.levels, batches: Array(three.prefix(2))
    )
    #expect(cloud.freeSlotCount == 0)
    #expect(throws: SlotPoolError.insufficientFreeSlots(needed: 1, free: 0)) {
        try cloud.addBatches(
            positionsXYZLow: p.low, positionsXYZMed: p.med, positionsXYZHigh: p.high,
            colors: p.colors, levels: p.levels, batches: p.batches
        )
    }
}

@Test func addBatchesThrowsWhenABatchIsWiderThanASlot() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    slotPoolTestLock.lock(); defer { slotPoolTestLock.unlock() }
    let cloud = pool(device, slotCapacity: 4, pointsPerBatch: 64)
    let p = payload(points: 100) // 100 > 64: packed at the wrong granularity

    #expect(throws: SlotPoolError.batchExceedsSlotCapacity(numPoints: 100, pointsPerBatch: 64)) {
        try cloud.addBatches(
            positionsXYZLow: p.low, positionsXYZMed: p.med, positionsXYZHigh: p.high,
            colors: p.colors, levels: p.levels, batches: p.batches
        )
    }
    #expect(cloud.freeSlotCount == 4)
}

@Test func addBatchesThrowsOnATruncatedBlob() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    slotPoolTestLock.lock(); defer { slotPoolTestLock.unlock() }
    let cloud = pool(device, slotCapacity: 4, pointsPerBatch: 128)
    let p = payload(points: 100)

    // Colours short by ten points.
    #expect(throws: SlotPoolError.sourceDataTooSmall(blob: .colors, needPoints: 100, havePoints: 90)) {
        try cloud.addBatches(
            positionsXYZLow: p.low, positionsXYZMed: p.med, positionsXYZHigh: p.high,
            colors: p.colors.prefix(90 * 4), levels: p.levels, batches: p.batches
        )
    }
    // Levels are 1 B/point, so the shortfall is counted in points, not bytes.
    #expect(throws: SlotPoolError.sourceDataTooSmall(blob: .levels, needPoints: 100, havePoints: 99)) {
        try cloud.addBatches(
            positionsXYZLow: p.low, positionsXYZMed: p.med, positionsXYZHigh: p.high,
            colors: p.colors, levels: p.levels.prefix(99), batches: p.batches
        )
    }
    #expect(cloud.freeSlotCount == 4, "validation runs before any slot is taken")

    // The same blobs with honest metadata are accepted.
    let slots = try? cloud.addBatches(
        positionsXYZLow: p.low, positionsXYZMed: p.med, positionsXYZHigh: p.high,
        colors: p.colors, levels: p.levels, batches: p.batches
    )
    #expect(slots?.count == 1)
    #expect(cloud.residentPointCount == 100)
}

/// A batch declaring zero points reads nothing, so it imposes no blob-length
/// requirement — it still claims (and blanks) a slot. Guards the `numPoints > 0`
/// filter in the validator against over-eager rejection.
@Test func addBatchesAcceptsEmptyBatchesWithEmptyBlobs() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    slotPoolTestLock.lock(); defer { slotPoolTestLock.unlock() }
    let cloud = pool(device, slotCapacity: 4, pointsPerBatch: 128)

    let slots = try cloud.addBatches(
        positionsXYZLow: Data(), positionsXYZMed: Data(), positionsXYZHigh: Data(),
        colors: Data(), levels: Data(),
        batches: [RasterBatch(min: .zero, max: .one, numPoints: 0, firstPoint: 0)]
    )
    #expect(slots.count == 1)
    #expect(cloud.residentPointCount == 0)
    #expect(cloud.freeSlotCount == 3)

    // An empty `batches` array is a no-op, not an error.
    let none = try cloud.addBatches(
        positionsXYZLow: Data(), positionsXYZMed: Data(), positionsXYZHigh: Data(),
        colors: Data(), levels: Data(), batches: []
    )
    #expect(none.isEmpty)
    #expect(cloud.freeSlotCount == 3)
}
