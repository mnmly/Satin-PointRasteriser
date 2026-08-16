import Foundation
import Metal
import Satin
import SatinPointRasteriser
import SatinPointRasteriserStreaming
import SwiftPDAL
import Testing
import simd

// Adapter unit tests driven by a public-API-only mock source (no real COPC
// file, no @testable). Now possible because SwiftPDAL exposes public memberwise
// inits for StreamingSourceInfo / ResidentChunk / StreamingDecodeStats.

/// Serializes these GPU-touching tests (each allocates a Metal context + slot
/// pool); avoids concurrent-Metal flakiness under swift-testing's parallel run.
nonisolated(unsafe) let streamingMockLock = NSLock()

/// Minimal in-memory `StreamingPointCloudSource` built from public API only.
private final class MockStreamingSource: StreamingPointCloudSource, @unchecked Sendable {
    let info: StreamingSourceInfo
    private let lock = NSLock()
    private var queued: [StreamingUpdate] = []
    private var stats = StreamingDecodeStats()
    private(set) var lastTargetScreenSize: Float?
    private(set) var lastBudget: Int?
    private(set) var closed = false

    init(info: StreamingSourceInfo) { self.info = info }

    func enqueue(_ u: StreamingUpdate) { lock.withLock { queued.append(u) } }
    func setStats(_ s: StreamingDecodeStats) { lock.withLock { stats = s } }

    func submit(view: StreamingCameraView) {}
    func setBudget(_ bytes: Int) { lock.withLock { lastBudget = bytes } }
    func pollLatest() -> StreamingUpdate? { lock.withLock { queued.isEmpty ? nil : queued.removeFirst() } }
    func nextUpdate() async -> StreamingUpdate? { pollLatest() }
    func cancel(_ chunkIDs: [ChunkID]) {}
    func close() { lock.withLock { closed = true } }
    func setTargetChunkScreenSize(_ pixels: Float) { lock.withLock { lastTargetScreenSize = pixels } }
    func decodeStats() -> StreamingDecodeStats { lock.withLock { stats } }
}

private func mockInfo(pointsPerBatch: Int = 256, maxDepth: Int = 6) -> StreamingSourceInfo {
    StreamingSourceInfo(
        bounds: Bounds(min: SIMD3<Float>(repeating: -1), max: SIMD3<Float>(repeating: 1)),
        originShift: SIMD3<Double>(0, 0, 0),
        totalPoints: 1_000_000,
        maxDepth: maxDepth,
        pointsPerBatch: pointsPerBatch,
        bytesPerPoint: 17,
        availableDimensions: []
    )
}

private func mockChunk(depth: Int, x: Int, points: Int) -> ResidentChunk {
    let id = ChunkID(depth: depth, x: x, y: 0, z: 0)
    let batch = StreamingRasterBatch(
        state: 1, min: SIMD3<Float>(repeating: -1), max: SIMD3<Float>(repeating: 1),
        numPoints: UInt32(points), firstPoint: 0, fileIndex: 0
    )
    return ResidentChunk(
        id: id, batches: [batch],
        xyzLow: Data(count: points * 4), xyzMed: Data(count: points * 4), xyzHigh: Data(count: points * 4),
        colors: Data(count: points * 4), levels: Data(count: points)
    )
}

private func makeCloud(_ device: MTLDevice, slotCapacity: Int, pointsPerBatch: Int) -> (Context, PointRasteriserPointCloud, PerspectiveCamera) {
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let cloud = PointRasteriserPointCloud(context: context, slotCapacity: slotCapacity, pointsPerBatch: pointsPerBatch, label: "MockPool")
    let cam = PerspectiveCamera(context: context, position: [0, 0, 3], near: 0.01, far: 100, fov: 45)
    cam.aspect = 1
    cam.lookAt(target: .zero)
    return (context, cloud, cam)
}

@Test func adapterKeepsSourcePinnedCoarseAndEvictsFine() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 32, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    adapter.coarsePinnedDepth = 2 // mirror the source option (telemetry only)
    let vp = SIMD2<Float>(256, 256)

    // Add 2 coarse (depth 0,1) + 2 fine (depth 3,4).
    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 0, x: 0, points: 200),
        mockChunk(depth: 1, x: 0, points: 200),
        mockChunk(depth: 3, x: 0, points: 200),
        mockChunk(depth: 4, x: 0, points: 200),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 4)
    #expect(adapter.pinnedResidentChunks == 2, "depth 0,1 should count as pinned coverage")

    // The source evicts ONLY the fine nodes (it never lists pinned in `removed`).
    source.enqueue(StreamingUpdate(added: [], removed: [
        ChunkID(depth: 3, x: 0, y: 0, z: 0),
        ChunkID(depth: 4, x: 0, y: 0, z: 0),
    ]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 2, "fine nodes evicted")
    #expect(adapter.pinnedResidentChunks == 2, "coarse coverage held (never uncovered)")
    #expect(adapter.totalChunksEvicted == 2)
}

@Test func adapterUploadsInPriorityOrderAndRetriesSlotFull() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    // Pool holds only 2 slots; add 3 chunks in priority order A,B,C.
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 2, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 200), // A
        mockChunk(depth: 3, x: 1, points: 200), // B
        mockChunk(depth: 3, x: 2, points: 200), // C
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    // A + B fill the pool (priority order); C can't fit → parked + starvation.
    #expect(adapter.residentChunks == 2)
    #expect(adapter.pendingUploadCount == 1, "C should stay pending")
    #expect(adapter.starvedTickCount == 1, "slot-full should register starvation")

    // Free a slot (evict A) → the retried C uploads on the next tick.
    source.enqueue(StreamingUpdate(added: [], removed: [ChunkID(depth: 3, x: 0, y: 0, z: 0)]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 2, "B + C now resident")
    #expect(adapter.pendingUploadCount == 0, "C uploaded after retry")
    #expect(adapter.totalChunksUploaded == 3, "all three eventually uploaded")
}

@Test func adapterSurfacesDecodeStatsAndRetarget() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    source.setStats(StreamingDecodeStats(pendingRequests: 7, inFlightDecodes: 3, decodedChunks: 10, decodedPoints: 100_000))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.decodePendingRequests == 7)
    #expect(adapter.decodeInFlight == 3)

    // Second sample after a delay → nonzero decode-rate EMA from monotonic points.
    Thread.sleep(forTimeInterval: 0.08)
    source.setStats(StreamingDecodeStats(pendingRequests: 2, inFlightDecodes: 1, decodedChunks: 20, decodedPoints: 300_000))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.decodePendingRequests == 2)
    #expect(adapter.decodedPointsPerSecond > 0, "rate should be derived from monotonic decodedPoints")

    // Live retarget passes through to the source.
    adapter.setTargetChunkScreenSize(64)
    #expect(source.lastTargetScreenSize == 64)
}

// MARK: - Sticky error / pool-blocked flag (per-tick semantics)

/// Regression: `lastError` and `uploadBlockedOnFullPool` describe the **most
/// recent** pump only. Both used to latch — a single slot-pool squeeze pinned the
/// notice string forever and left `residencyState` reporting
/// `.settled(.clamped(byPool: true))` for the rest of the process, which the WABF
/// host reads every frame.
@Test func adapterClearsTransientErrorAndPoolFlagOnTheNextCleanPump() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 2, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    // A fresh, idle pump has nothing to do (early return) → clean state.
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.lastError == nil)
    #expect(adapter.uploadBlockedOnFullPool == false)

    // Squeeze the pool: 3 chunks into 2 slots → the third starves.
    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 200),
        mockChunk(depth: 3, x: 1, points: 200),
        mockChunk(depth: 3, x: 2, points: 200),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.uploadBlockedOnFullPool, "slot-full tick should raise the pool-blocked flag")
    #expect(adapter.lastError != nil, "slot-full tick should raise a notice")
    #expect(adapter.residencyState == .settled(.clamped(byBudget: false, byPool: true)))

    // Free a slot → the parked chunk uploads → both signals must clear.
    source.enqueue(StreamingUpdate(added: [], removed: [ChunkID(depth: 3, x: 0, y: 0, z: 0)]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.pendingUploadCount == 0)
    #expect(adapter.uploadBlockedOnFullPool == false, "a clean pump must clear the pool-blocked flag")
    #expect(adapter.lastError == nil, "a clean pump must clear the stale notice")
    #expect(adapter.residencyState == .settled(.full))

    // A pump with nothing pending (the early-return path) keeps it clear.
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.uploadBlockedOnFullPool == false)
    #expect(adapter.lastError == nil)
}

/// Regression: `close()` drops the upload backlog, so it must drop the
/// "blocked on a full slot pool" verdict with it — a closed adapter has nothing
/// left to place and must not keep reporting `.clamped(byPool: true)`.
@Test func adapterCloseClearsPoolBlockedFlag() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 1, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 200),
        mockChunk(depth: 3, x: 1, points: 200),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.uploadBlockedOnFullPool)
    #expect(adapter.pendingUploadCount == 1)

    adapter.close()
    #expect(source.closed)
    #expect(adapter.pendingUploadCount == 0, "close drops the backlog")
    #expect(adapter.uploadBlockedOnFullPool == false, "close must clear the pool-blocked flag")
    #expect(adapter.lastError == nil, "close must clear the stale notice")
    #expect(adapter.residencyState == .settled(.full))
}

// MARK: - Per-tick upload byte budget

/// The per-tick upload budget is measured in **bytes** (the real hitch cost), not
/// chunks. With a byte budget below one chunk's payload exactly one chunk lands
/// per tick even though `maxChunkUploadsPerTick` would allow 32 — and progress
/// still advances, because the first chunk of a tick is always admitted.
@Test func adapterBoundsUploadsByBytesAndAlwaysAdmitsOneChunk() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)
    // 200 points × 17 B = 3400 B per chunk; a 1-byte budget still admits one.
    adapter.maxUploadBytesPerTick = 1
    #expect(adapter.maxChunkUploadsPerTick == 32, "chunk cap must not be the limiter here")

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))
    for tick in 1 ... 4 {
        adapter.update(camera: cam, viewport: vp)
        #expect(adapter.residentChunks == tick, "tick \(tick): byte budget should admit exactly one chunk")
        #expect(adapter.uploadBlockedOnFullPool == false, "byte-budget throttling is not pool starvation")
    }
    #expect(adapter.pendingUploadCount == 0)

    // A budget comfortably above the backlog drains it in a single tick.
    let (_, cloud2, _) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source2 = MockStreamingSource(info: mockInfo())
    let adapter2 = StreamingAdapter(source: source2, cloud: cloud2)
    source2.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))
    adapter2.update(camera: cam, viewport: vp)
    #expect(adapter2.residentChunks == 4, "the default 4 MB budget should drain a 13 KB backlog in one tick")
}

/// `pinnedResidentChunks` is now maintained incrementally; changing
/// `coarsePinnedDepth` after chunks are resident must still recount correctly.
@Test func adapterRecountsPinnedChunksWhenPinnedDepthChanges() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    adapter.coarsePinnedDepth = 1
    let vp = SIMD2<Float>(256, 256)

    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 0, x: 0, points: 100),
        mockChunk(depth: 1, x: 0, points: 100),
        mockChunk(depth: 2, x: 0, points: 100),
        mockChunk(depth: 3, x: 0, points: 100),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.pinnedResidentChunks == 2)

    adapter.coarsePinnedDepth = 2
    #expect(adapter.pinnedResidentChunks == 3, "raising the mirror depth should recount immediately")
    adapter.coarsePinnedDepth = -1
    #expect(adapter.pinnedResidentChunks == 0, "no pinning = no pinned coverage")

    adapter.coarsePinnedDepth = 3
    source.enqueue(StreamingUpdate(added: [], removed: [ChunkID(depth: 3, x: 0, y: 0, z: 0)]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.pinnedResidentChunks == 3, "eviction should decrement the incremental count")
}
