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
    /// The most recent submission, always as a list (a single-view submit is a
    /// one-element union) so a test can assert on either form.
    private(set) var lastViews: [StreamingCameraView]?

    init(info: StreamingSourceInfo) { self.info = info }

    func enqueue(_ u: StreamingUpdate) { lock.withLock { queued.append(u) } }
    func setStats(_ s: StreamingDecodeStats) { lock.withLock { stats = s } }
    /// Updates the adapter has not polled yet.
    var queuedUpdateCount: Int { lock.withLock { queued.count } }

    func submit(view: StreamingCameraView) { lock.withLock { lastViews = [view] } }
    func submit(views: [StreamingCameraView]) { lock.withLock { lastViews = views } }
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

/// A decode that outruns the upload budget must queue in the source, not in
/// the adapter: the adapter stops polling once it holds a few ticks of work,
/// and resumes as that drains.
@Test func adapterLeavesWhatItCannotUploadSoonWithTheSource() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 64, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)
    adapter.maxChunkUploadsPerTick = 1   // backlog limit: 4 chunks

    source.enqueue(StreamingUpdate(added: (0 ..< 6).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))
    source.enqueue(StreamingUpdate(added: (6 ..< 12).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))

    adapter.update(camera: cam, viewport: vp)   // takes the first delta, uploads 1
    #expect(adapter.pendingUploadCount == 5)
    adapter.update(camera: cam, viewport: vp)   // 5 pending ≥ 4: no poll
    adapter.update(camera: cam, viewport: vp)   // 4 pending ≥ 4: no poll
    #expect(source.queuedUpdateCount == 1, "the second delta stays with the source while the backlog is deep")
    #expect(adapter.pendingUploadCount == 3)

    adapter.update(camera: cam, viewport: vp)   // 3 pending < 4: polls again
    #expect(source.queuedUpdateCount == 0)

    var ticks = 0
    while adapter.pendingUploadCount > 0, ticks < 32 {
        adapter.update(camera: cam, viewport: vp)
        ticks += 1
    }
    #expect(adapter.residentChunks == 12, "nothing is lost by waiting")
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

/// Regression: `notices` and `uploadBlockedOnFullPool` describe the **most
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
    #expect(adapter.notices.isEmpty)
    #expect(adapter.uploadBlockedOnFullPool == false)

    // Squeeze the pool: 3 chunks into 2 slots → the third starves.
    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 200),
        mockChunk(depth: 3, x: 1, points: 200),
        mockChunk(depth: 3, x: 2, points: 200),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.uploadBlockedOnFullPool, "slot-full tick should raise the pool-blocked flag")
    #expect(adapter.notices == [.slotPoolFull(capacity: 2)], "slot-full tick should raise a typed notice")
    #expect(adapter.residencyState == .settled(.clamped(byBudget: false, byPool: true)))

    // Free a slot → the parked chunk uploads → both signals must clear.
    source.enqueue(StreamingUpdate(added: [], removed: [ChunkID(depth: 3, x: 0, y: 0, z: 0)]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.pendingUploadCount == 0)
    #expect(adapter.uploadBlockedOnFullPool == false, "a clean pump must clear the pool-blocked flag")
    #expect(adapter.notices.isEmpty, "a clean pump must clear the stale notice")
    #expect(adapter.residencyState == .settled(.full))

    // A pump with nothing pending (the early-return path) keeps it clear.
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.uploadBlockedOnFullPool == false)
    #expect(adapter.notices.isEmpty)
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
    #expect(adapter.notices.isEmpty, "close must clear the stale notice")
    #expect(adapter.residencyState == .settled(.full))
}

// MARK: - Per-tick upload byte budget

/// The per-tick upload budget is measured in **bytes** (the real hitch cost), not
/// chunks. With a byte budget below one chunk's payload exactly one chunk lands
/// per tick even though `maxChunkUploadsPerTick` would allow 128 — and progress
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
    #expect(adapter.maxChunkUploadsPerTick == 128, "chunk cap must not be the limiter here")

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
    #expect(adapter2.residentChunks == 4, "the default 16 MB budget should drain a 13 KB backlog in one tick")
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

// MARK: - 0.2.0: typed notices, latched oversize flag

/// A chunk needing more slots than the whole pool can never be placed, so the
/// adapter **drops** it (rather than parking it forever) with a typed notice —
/// and latches `hasEverDroppedOversizedChunk`, because the per-tick notice
/// clears on the very next pump and the resulting hole in the scene does not.
@Test func adapterDropsOversizedChunkAndLatchesTheFlag() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    // 1-slot pool; the chunk below needs 2.
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 1, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    let twoBatch = ResidentChunk(
        id: ChunkID(depth: 3, x: 0, y: 0, z: 0),
        batches: (0 ..< 2).map { b in
            StreamingRasterBatch(
                state: 1, min: SIMD3<Float>(repeating: -1), max: SIMD3<Float>(repeating: 1),
                numPoints: 100, firstPoint: UInt32(b * 100), fileIndex: 0
            )
        },
        xyzLow: Data(count: 200 * 4), xyzMed: Data(count: 200 * 4), xyzHigh: Data(count: 200 * 4),
        colors: Data(count: 200 * 4), levels: Data(count: 200)
    )
    #expect(adapter.hasEverDroppedOversizedChunk == false)

    source.enqueue(StreamingUpdate(added: [twoBatch], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.notices == [.chunkExceedsPoolCapacity(needed: 2, capacity: 1)])
    #expect(adapter.hasEverDroppedOversizedChunk, "the drop must latch")
    #expect(adapter.residentChunks == 0)
    #expect(adapter.pendingUploadCount == 0, "an unplaceable chunk is dropped, not parked")

    // The per-tick notice clears; the latch does not — that is the whole point.
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.notices.isEmpty)
    #expect(adapter.hasEverDroppedOversizedChunk)
    adapter.close()
    #expect(adapter.hasEverDroppedOversizedChunk, "close() must not erase a sizing misconfiguration")
}

// MARK: - 0.2.0: submit(views:)

/// `submit(views:)` unions several renderer cameras into one residency target,
/// forwarding one `StreamingCameraView` per `StreamingView` to the source.
@Test func adapterSubmitsMultipleViewsAsOneUnion() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (context, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)

    let cam2 = PerspectiveCamera(context: context, position: [5, 0, 0], near: 0.01, far: 100, fov: 60)
    cam2.aspect = 1
    cam2.lookAt(target: .zero)

    adapter.submit(views: [
        StreamingView(camera: cam, viewport: SIMD2<Float>(256, 256)),
        StreamingView(camera: cam2, viewport: SIMD2<Float>(512, 1024)),
    ])
    #expect(source.lastViews?.count == 2, "both views should reach the source as one union")
    // Each view carries its own camera position + its own pixel scale.
    #expect(source.lastViews?[0].position == cam.worldPosition)
    #expect(source.lastViews?[1].position == cam2.worldPosition)
    #expect(source.lastViews?[1].pixelScale == PointRasteriserStreamingProjection.screenSpacePixelScale(
        viewportHeight: 1024, projectionMatrix: cam2.projectionMatrix
    ))

    // update(views:) is submit + pump.
    source.enqueue(StreamingUpdate(added: [mockChunk(depth: 3, x: 0, points: 100)], removed: []))
    adapter.update(views: [StreamingView(camera: cam, viewport: SIMD2<Float>(256, 256))])
    #expect(source.lastViews?.count == 1)
    #expect(adapter.residentChunks == 1, "update(views:) must pump as well as submit")
}

// MARK: - 0.2.0: merged telemetry

/// `merged` is what a multi-cloud HUD needs: counts sum, flags OR, notices
/// concatenate de-duplicated, and the scene state is the weakest member state.
@Test func mergedTelemetryAggregatesAcrossAdapters() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let vp = SIMD2<Float>(256, 256)

    // A: settled and clean (2 chunks in an 8-slot pool).
    let (_, cloudA, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let sourceA = MockStreamingSource(info: mockInfo())
    let adapterA = StreamingAdapter(source: sourceA, cloud: cloudA)
    sourceA.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 100),
        mockChunk(depth: 3, x: 1, points: 100),
    ], removed: []))
    adapterA.update(camera: cam, viewport: vp)

    // B: pool-clamped (3 chunks into 2 slots).
    let (_, cloudB, _) = makeCloud(device, slotCapacity: 2, pointsPerBatch: 256)
    let sourceB = MockStreamingSource(info: mockInfo())
    let adapterB = StreamingAdapter(source: sourceB, cloud: cloudB)
    sourceB.enqueue(StreamingUpdate(added: (0 ..< 3).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapterB.update(camera: cam, viewport: vp)

    let m = StreamingResidencyTelemetry.merged([adapterA.telemetry, adapterB.telemetry])
    #expect(m.poolCapacity == 10, "8 + 2 slots")
    #expect(m.freeSlots == 6, "6 free in A, 0 in B")
    #expect(m.residentChunks == 4, "2 + 2")
    #expect(m.residentPoints == 400)
    #expect(m.pendingUploadCount == 1, "B's parked chunk")
    #expect(m.totalChunksUploaded == 4)
    #expect(m.starvedTickCount == 1)
    #expect(m.notices == [.slotPoolFull(capacity: 2)], "A is clean, B's notice carries")
    #expect(m.state == .settled(.clamped(byBudget: false, byPool: true)),
            "one pool-clamped member clamps the scene")
    #expect(m.hasEverDroppedOversizedChunk == false)

    // Merging nothing is a clean, empty, settled scene.
    let empty = StreamingResidencyTelemetry.merged([])
    #expect(empty.state == .settled(.full))
    #expect(empty.poolCapacity == 0 && empty.residentChunks == 0 && empty.notices.isEmpty)

    // A single member merges to itself (every rule is identity on one input).
    let solo = StreamingResidencyTelemetry.merged([adapterA.telemetry])
    #expect(solo.residentChunks == adapterA.telemetry.residentChunks)
    #expect(solo.state == adapterA.telemetry.state)
}

// MARK: - 0.2.0: slot-pool sizing factory

/// The factory encodes the sizing rule the example app used to hand-roll:
/// budget ÷ bytes-per-slot, doubled for slot granularity, clamped by the
/// threadgroup ceiling divided across the concurrently streaming clouds.
@Test func slotCapacityFactoryMatchesTheDocumentedFormula() {
    let info = mockInfo(pointsPerBatch: 1024) // 1024 × 17 B = 17408 B per slot
    let budget = 64 * 1024 * 1024

    let expected = (budget / (1024 * 17)) * 2
    #expect(StreamingAdapter.slotCapacity(for: info, budgetBytes: budget) == expected)

    // Sharing divides the ceiling, not the budget (the caller splits that).
    let huge = 64 * 1024 * 1024 * 1024
    #expect(StreamingAdapter.slotCapacity(for: info, budgetBytes: huge) == StreamingAdapter.maxSlotCapacity)
    #expect(StreamingAdapter.slotCapacity(for: info, budgetBytes: huge, sharingWith: 4)
        == StreamingAdapter.maxSlotCapacity / 4)

    // Degenerate inputs still yield a usable pool rather than 0 or a crash.
    #expect(StreamingAdapter.slotCapacity(for: info, budgetBytes: 0) == 2)
    #expect(StreamingAdapter.slotCapacity(for: info, budgetBytes: budget, sharingWith: 0) > 0)

    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let cloud = StreamingAdapter.makeCloud(context: context, source: info, budgetBytes: 4 * 1024 * 1024)
    #expect(cloud.isSlotPool)
    #expect(cloud.pointsPerBatch == info.pointsPerBatch, "slot width must match the decoder's granularity")
    #expect(cloud.batchCount == StreamingAdapter.slotCapacity(for: info, budgetBytes: 4 * 1024 * 1024))
}

// MARK: - 0.2.0: chunkTransform

/// A transform that rewrites a chunk's colour blob: the bytes the pool receives
/// are the transformed ones, not the source's.
@Test func chunkTransformRewritesUploadedPayload() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    let magenta: UInt32 = 0xFF_FF_00_FF
    adapter.chunkTransform = { chunk in
        let points = chunk.totalPointCount
        var recoloured = Data(count: points * 4)
        recoloured.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt32.self)
            for i in 0 ..< points { out[i] = magenta }
        }
        return StreamingChunk(
            id: chunk.id, batches: chunk.batches,
            xyzLow: chunk.xyzLow, xyzMed: chunk.xyzMed, xyzHigh: chunk.xyzHigh,
            colors: recoloured, levels: chunk.levels
        )
    }

    source.enqueue(StreamingUpdate(added: [mockChunk(depth: 3, x: 0, points: 200)], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 1)
    #expect(cloud.residentPointCount == 200)

    // Read the slot's colours straight out of the GPU-visible buffer: the mock
    // chunk ships all-zero colours, so anything magenta came from the transform.
    let colours = cloud.colorsBuffer!.contents().bindMemory(to: UInt32.self, capacity: 200)
    for i in 0 ..< 200 {
        #expect(colours[i] == magenta, "point \(i) should carry the transformed colour")
    }
}

/// A decimating transform: fewer points and rewritten batches. The pool must
/// take the *post-transform* shape — slot demand, resident point count and the
/// per-tick byte budget all measured after the hook.
@Test func chunkTransformCanChangePointCounts() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    // Keep the first half of every batch.
    adapter.chunkTransform = { chunk in
        var kept = 0
        let batches: [StreamingRasterBatch] = chunk.batches.map { b in
            let n = Int(b.numPoints) / 2
            var out = b
            out.firstPoint = UInt32(kept)
            out.numPoints = UInt32(n)
            kept += n
            return out
        }
        func half(_ d: Data, stride: Int) -> Data { d.prefix(kept * stride) }
        return StreamingChunk(
            id: chunk.id, batches: batches,
            xyzLow: half(chunk.xyzLow, stride: 4), xyzMed: half(chunk.xyzMed, stride: 4),
            xyzHigh: half(chunk.xyzHigh, stride: 4), colors: half(chunk.colors, stride: 4),
            levels: half(chunk.levels, stride: 1)
        )
    }

    source.enqueue(StreamingUpdate(added: [mockChunk(depth: 3, x: 0, points: 200)], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 1)
    #expect(cloud.residentPointCount == 100, "the decimated count, not the source's 200")

    // Eviction still keys on the source's chunk id, so the slots come back.
    source.enqueue(StreamingUpdate(added: [], removed: [ChunkID(depth: 3, x: 0, y: 0, z: 0)]))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 0)
    #expect(cloud.freeSlotCount == 8, "a transformed chunk's slots must still be freed on eviction")
}

/// A transform returning `nil` drops the chunk: nothing uploaded, no slot
/// consumed, no backlog left behind — and the adapter still settles.
@Test func chunkTransformReturningNilSkipsTheChunk() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 4, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    // Drop the odd-x chunks, keep the even ones.
    adapter.chunkTransform = { $0.id.x % 2 == 0 ? $0 : nil }

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapter.update(camera: cam, viewport: vp)

    #expect(adapter.residentChunks == 2, "only the even chunks upload")
    #expect(cloud.freeSlotCount == 2, "a dropped chunk must not consume a slot")
    #expect(adapter.totalChunksUploaded == 2)
    #expect(adapter.pendingUploadCount == 0, "dropped chunks leave no backlog")
    #expect(adapter.notices.isEmpty, "dropping is deliberate, not a notice-worthy failure")
    #expect(adapter.isCaughtUp, "isCaughtUp must still settle when chunks are dropped")
    #expect(adapter.residencyState == .settled(.full))
}

// MARK: - 0.2.x: the re-process seam (lifecycle callbacks + invalidate)

/// Repaint every point of a chunk — a stand-in for a real per-chunk processing
/// pass, cheap enough to assert on byte-for-byte in the pool's colour buffer.
private func recoloured(_ chunk: StreamingChunk, _ colour: UInt32) -> StreamingChunk {
    let points = chunk.totalPointCount
    var out = Data(count: points * 4)
    out.withUnsafeMutableBytes { raw in
        let p = raw.bindMemory(to: UInt32.self)
        for i in 0 ..< points { p[i] = colour }
    }
    return StreamingChunk(
        id: chunk.id, batches: chunk.batches,
        xyzLow: chunk.xyzLow, xyzMed: chunk.xyzMed, xyzHigh: chunk.xyzHigh,
        colors: out, levels: chunk.levels
    )
}

/// Read a slot's first `points` colours straight out of the GPU-visible buffer —
/// the ground truth for "what actually landed in the pool".
private func slotColours(_ cloud: PointRasteriserPointCloud, slot: Int, points: Int) -> [UInt32] {
    let base = cloud.colorsBuffer!.contents()
        .bindMemory(to: UInt32.self, capacity: cloud.batchCount * cloud.pointsPerBatch)
    return (0 ..< points).map { base[slot * cloud.pointsPerBatch + $0] }
}

private let redTint: UInt32 = 0xFF_00_00_FF
private let greenTint: UInt32 = 0xFF_00_FF_00

/// The consumer side-table contract: `onChunkResident` fires exactly once per
/// uploaded chunk with the slots it took, `onChunkEvicted` fires exactly once
/// when those slots go away, and a table maintained purely from the two stays in
/// lockstep with the adapter's own `slots(for:)` / `residentChunkIDs`.
@Test func chunkLifecycleCallbacksBackAConsumerSideTable() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    // Exactly the fork's `slotsByChunk` — but maintained by the consumer.
    var table: [ChunkID: [Int]] = [:]
    var residentCalls: [ChunkID: Int] = [:]
    var evictCalls: [ChunkID: Int] = [:]
    adapter.onChunkResident = { chunk, slots in
        table[chunk.id] = slots
        residentCalls[chunk.id, default: 0] += 1
    }
    adapter.onChunkEvicted = { id in
        table.removeValue(forKey: id)
        evictCalls[id, default: 0] += 1
    }

    // x=3 is dropped by the transform: it must produce no callback at all.
    adapter.chunkTransform = { $0.id.x == 3 ? nil : $0 }

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapter.update(camera: cam, viewport: vp)

    #expect(table.count == 3, "one entry per uploaded chunk; the dropped one must not appear")
    #expect(residentCalls.values.allSatisfy { $0 == 1 }, "exactly one resident callback per chunk")
    #expect(residentCalls[ChunkID(depth: 3, x: 3, y: 0, z: 0)] == nil, "a dropped chunk never lands")
    #expect(evictCalls.isEmpty, "nothing has been evicted yet")

    // The table the callbacks built matches the adapter's own introspection.
    #expect(Set(table.keys) == adapter.residentChunkIDs)
    for (id, slots) in table {
        #expect(adapter.slots(for: id) == slots, "callback slots must match slots(for:)")
        #expect(slots.count == 1, "a one-batch chunk takes one slot")
    }
    #expect(Set(table.values.flatMap { $0 }).count == 3, "slots must be distinct across chunks")

    // Evict one: the entry goes, and only that entry.
    let evicted = ChunkID(depth: 3, x: 0, y: 0, z: 0)
    source.enqueue(StreamingUpdate(added: [], removed: [evicted]))
    adapter.update(camera: cam, viewport: vp)

    #expect(evictCalls == [evicted: 1], "exactly one eviction callback, for the evicted chunk only")
    #expect(table[evicted] == nil)
    #expect(adapter.slots(for: evicted) == nil)
    #expect(Set(table.keys) == adapter.residentChunkIDs)
    #expect(table.count == 2)
}

/// A chunk the source evicts *before* it is ever uploaded never became resident,
/// so it must not fire an eviction callback — a consumer side table has nothing
/// to drop, and a spurious call would look like a real chunk disappearing.
@Test func evictionOfANeverUploadedChunkFiresNoCallback() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    // 1-slot pool: the second chunk parks in the backlog, un-uploaded.
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 1, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var evicted: [ChunkID] = []
    adapter.onChunkEvicted = { evicted.append($0) }

    let parked = ChunkID(depth: 3, x: 1, y: 0, z: 0)
    source.enqueue(StreamingUpdate(added: [
        mockChunk(depth: 3, x: 0, points: 100),
        mockChunk(depth: 3, x: 1, points: 100),
    ], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.pendingUploadCount == 1)

    source.enqueue(StreamingUpdate(added: [], removed: [parked]))
    adapter.update(camera: cam, viewport: vp)
    #expect(evicted.isEmpty, "a decoded-but-never-uploaded chunk was never resident")
    #expect(adapter.totalPendingDroppedByEviction == 1)
}

/// The headline: switch the transform, `invalidateResidentChunks()`, pump, and
/// **every** resident chunk carries the new transform's bytes — with no
/// re-streaming, no slot leak, and a settled adapter at the end.
@Test func invalidateReprocessesEveryResidentChunkWithTheNewTransform() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var table: [ChunkID: [Int]] = [:]
    adapter.onChunkResident = { table[$0.id] = $1 }
    adapter.onChunkEvicted = { table.removeValue(forKey: $0) }

    adapter.retainsRawChunks = true
    var tint = redTint
    adapter.chunkTransform = { recoloured($0, tint) }

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapter.update(camera: cam, viewport: vp)

    #expect(adapter.residentChunks == 4)
    let freeSlotsWhenFull = cloud.freeSlotCount
    #expect(freeSlotsWhenFull == 4)
    for (_, slots) in table {
        #expect(slotColours(cloud, slot: slots[0], points: 100).allSatisfy { $0 == redTint },
                "T1's bytes must be what landed")
    }
    #expect(adapter.isCaughtUp)

    // Graph edit: swap the transform and invalidate. Nothing changes until pump.
    tint = greenTint
    #expect(adapter.invalidateResidentChunks() == 4, "every resident chunk queues")
    #expect(adapter.pendingReprocessCount == 4)
    #expect(adapter.pendingUploadCount == 4, "re-processing reuses the ordinary upload backlog")
    #expect(adapter.isCaughtUp == false, "a queued re-process is outstanding work")
    #expect(adapter.residencyState == .streaming)
    #expect(slotColours(cloud, slot: table.values.first![0], points: 100).allSatisfy { $0 == redTint },
            "invalidate alone must not touch the GPU")

    // The default 16 MB tick budget swallows a 4 × 1.7 KB re-upload in one pump.
    adapter.update(camera: cam, viewport: vp)

    #expect(adapter.pendingReprocessCount == 0)
    #expect(adapter.pendingUploadCount == 0)
    #expect(adapter.residentChunks == 4, "the resident set is replaced, not shrunk")
    #expect(table.count == 4, "the side table is repopulated with the new slots")
    #expect(Set(table.keys) == adapter.residentChunkIDs)
    #expect(cloud.freeSlotCount == freeSlotsWhenFull, "no slot leak across a re-process")
    #expect(cloud.residentPointCount == 400)
    for (id, slots) in table {
        #expect(adapter.slots(for: id) == slots)
        #expect(slotColours(cloud, slot: slots[0], points: 100).allSatisfy { $0 == greenTint },
                "chunk \(id) must carry T2's bytes after invalidate")
    }
    #expect(adapter.isCaughtUp, "the adapter settles again once the backlog drains")
    #expect(adapter.telemetry.state == .settled(.full))
    #expect(adapter.notices.isEmpty)
    #expect(adapter.totalChunksEvicted == 0, "a re-process is not a source eviction")
}

/// With retention off — the default — the adapter never kept the pre-transform
/// bytes, so there is nothing to re-run the transform on. Documented behaviour:
/// `invalidateResidentChunks()` is a no-op returning `0`, and the pool keeps
/// whatever T1 put there.
@Test func invalidateIsANoOpWithoutRawChunkRetention() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var table: [ChunkID: [Int]] = [:]
    adapter.onChunkResident = { table[$0.id] = $1 }
    adapter.onChunkEvicted = { table.removeValue(forKey: $0) }

    #expect(adapter.retainsRawChunks == false, "retention must be opt-in")
    var tint = redTint
    adapter.chunkTransform = { recoloured($0, tint) }

    source.enqueue(StreamingUpdate(added: (0 ..< 3).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 3)

    tint = greenTint
    #expect(adapter.invalidateResidentChunks() == 0, "no retention → nothing to re-process")
    #expect(adapter.pendingReprocessCount == 0)
    #expect(adapter.isCaughtUp, "a no-op invalidate leaves no outstanding work")

    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 3, "the resident set is untouched")
    #expect(cloud.freeSlotCount == 5)
    for (_, slots) in table {
        #expect(slotColours(cloud, slot: slots[0], points: 100).allSatisfy { $0 == redTint },
                "the pool must still hold T1's bytes")
    }

    // Turning retention on does not retroactively capture already-resident
    // chunks — only ones uploaded from here on.
    adapter.retainsRawChunks = true
    #expect(adapter.invalidateResidentChunks() == 0, "retention is not retroactive")
    source.enqueue(StreamingUpdate(added: [mockChunk(depth: 3, x: 9, points: 100)], removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.invalidateResidentChunks() == 1, "only the newly-retained chunk re-processes")
}

/// Retention follows the **source's** resident set, not the pool's. A chunk the
/// transform filtered to nothing is still retained, so relaxing the filter and
/// invalidating brings it back — without re-streaming. (Tracking only the
/// *uploaded* chunks would strand it until the camera happened to move.)
@Test func invalidateRevivesChunksThePreviousTransformFilteredAway() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var table: [ChunkID: [Int]] = [:]
    adapter.onChunkResident = { table[$0.id] = $1 }
    adapter.onChunkEvicted = { table.removeValue(forKey: $0) }

    adapter.retainsRawChunks = true
    // A "filter" that starts by dropping everything above x == 0.
    var keepThreshold = 0
    adapter.chunkTransform = { $0.id.x <= keepThreshold ? recoloured($0, redTint) : nil }

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 100) }, removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 1, "3 of 4 chunks filtered away")
    #expect(table.count == 1)
    #expect(cloud.freeSlotCount == 7)

    // Relax the filter and invalidate: all four must be re-run, including the
    // three that never took a slot.
    keepThreshold = 3
    #expect(adapter.invalidateResidentChunks() == 4, "filtered-away chunks are still retained")
    adapter.update(camera: cam, viewport: vp)

    #expect(adapter.residentChunks == 4, "the filtered chunks come back with no re-stream")
    #expect(table.count == 4)
    #expect(Set(table.keys) == adapter.residentChunkIDs)
    #expect(cloud.freeSlotCount == 4, "no slot leak reviving three chunks")
    #expect(adapter.pendingReprocessCount == 0, "the invalidation marks must all clear")
    #expect(adapter.isCaughtUp)

    // Tighten it again: the same machinery removes them.
    keepThreshold = 0
    #expect(adapter.invalidateResidentChunks() == 4)
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 1)
    #expect(table.count == 1)
    #expect(cloud.freeSlotCount == 7, "re-filtering must return the slots")
    #expect(adapter.pendingReprocessCount == 0)
    #expect(adapter.isCaughtUp)
}

/// A large invalidate must morph across frames, not hitch one: the re-enqueued
/// chunks flow through the same `maxUploadBytesPerTick` drain as a fresh stream.
@Test func invalidateSpreadsAcrossPumpTicksUnderASmallByteBudget() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 16, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var table: [ChunkID: [Int]] = [:]
    adapter.onChunkResident = { table[$0.id] = $1 }
    adapter.onChunkEvicted = { table.removeValue(forKey: $0) }

    adapter.retainsRawChunks = true
    var tint = redTint
    adapter.chunkTransform = { recoloured($0, tint) }

    // Fill in one tick under the default budget…
    source.enqueue(StreamingUpdate(added: (0 ..< 8).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 8)
    let freeSlotsWhenFull = cloud.freeSlotCount

    // …then squeeze the budget below one chunk's 3.4 KB payload so exactly one
    // chunk can be re-processed per tick (one is always admitted).
    adapter.maxUploadBytesPerTick = 1
    tint = greenTint
    #expect(adapter.invalidateResidentChunks() == 8)

    var ticks = 0
    while adapter.pendingReprocessCount > 0, ticks < 32 {
        let before = adapter.pendingReprocessCount
        adapter.update(camera: cam, viewport: vp)
        ticks += 1
        #expect(adapter.pendingReprocessCount == before - 1,
                "tick \(ticks): the byte budget must admit exactly one re-process")
        // The pool is never left with a hole: each chunk's slots are freed and
        // refilled inside the same tick.
        #expect(adapter.residentChunks == 8, "tick \(ticks): the resident set must not dip")
        #expect(cloud.freeSlotCount == freeSlotsWhenFull, "tick \(ticks): no slot leak mid-drain")
        #expect(adapter.uploadBlockedOnFullPool == false, "byte-budget pacing is not pool starvation")
    }

    #expect(ticks == 8, "8 chunks at one per tick — a large invalidate must spread over many ticks")
    #expect(table.count == 8)
    for (_, slots) in table {
        #expect(slotColours(cloud, slot: slots[0], points: 200).allSatisfy { $0 == greenTint })
    }
    #expect(adapter.isCaughtUp)
}

/// Eviction wins over a queued re-process. A chunk the source drops while its
/// re-process is still in the backlog must lose its slots and its side-table
/// entry exactly once, must not come back, and must not strand a slot.
@Test func evictionDuringAnInvalidateWinsAndLeaksNothing() {
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    streamingMockLock.lock(); defer { streamingMockLock.unlock() }
    let (_, cloud, cam) = makeCloud(device, slotCapacity: 8, pointsPerBatch: 256)
    let source = MockStreamingSource(info: mockInfo())
    let adapter = StreamingAdapter(source: source, cloud: cloud)
    let vp = SIMD2<Float>(256, 256)

    var table: [ChunkID: [Int]] = [:]
    var evictCalls: [ChunkID: Int] = [:]
    var residentCalls: [ChunkID: Int] = [:]
    /// Every landing in order, so the test can pick a chunk the re-process
    /// queue has *not* reached yet (the queue's order follows a dictionary and
    /// is deliberately not specified).
    var landings: [ChunkID] = []
    adapter.onChunkResident = { chunk, slots in
        table[chunk.id] = slots
        residentCalls[chunk.id, default: 0] += 1
        landings.append(chunk.id)
    }
    adapter.onChunkEvicted = { id in
        table.removeValue(forKey: id)
        evictCalls[id, default: 0] += 1
    }

    adapter.retainsRawChunks = true
    var tint = redTint
    adapter.chunkTransform = { recoloured($0, tint) }

    source.enqueue(StreamingUpdate(added: (0 ..< 4).map { mockChunk(depth: 3, x: $0, points: 200) }, removed: []))
    adapter.update(camera: cam, viewport: vp)
    #expect(adapter.residentChunks == 4)
    #expect(cloud.freeSlotCount == 4)

    // One chunk re-processes per tick, so the eviction below lands while the
    // rest of the invalidate is still queued.
    adapter.maxUploadBytesPerTick = 1
    tint = greenTint
    #expect(adapter.invalidateResidentChunks() == 4)

    adapter.update(camera: cam, viewport: vp)   // re-processes exactly one chunk
    #expect(adapter.pendingReprocessCount == 3)
    #expect(landings.count == 5, "4 initial uploads + 1 re-process")

    // Evict a chunk that is still waiting its turn (i.e. not the one just
    // re-processed) so the eviction genuinely races a queued re-process.
    let reprocessedFirst = landings[4]
    let doomed = (0 ..< 4)
        .map { ChunkID(depth: 3, x: $0, y: 0, z: 0) }
        .first { $0 != reprocessedFirst }!
    #expect(table[doomed] != nil, "the doomed chunk is still resident with its old bytes")
    source.enqueue(StreamingUpdate(added: [], removed: [doomed]))

    var ticks = 0
    while adapter.pendingUploadCount > 0, ticks < 32 {
        adapter.update(camera: cam, viewport: vp)
        ticks += 1
    }

    #expect(adapter.pendingReprocessCount == 0, "the evicted chunk must not stay queued forever")
    #expect(adapter.pendingUploadCount == 0, "its re-enqueued copy must be discarded too")
    #expect(adapter.residentChunks == 3)
    #expect(table.count == 3)
    #expect(table[doomed] == nil, "eviction wins: no side-table entry survives")
    #expect(adapter.slots(for: doomed) == nil)
    #expect(evictCalls[doomed] == 1, "one eviction callback, not one per queued re-process")
    #expect(residentCalls[doomed] == 1, "the doomed chunk landed once and never came back")
    #expect(cloud.freeSlotCount == 5, "the evicted chunk's slot returns to the pool")
    #expect(cloud.residentPointCount == 600)
    for (_, slots) in table {
        #expect(slotColours(cloud, slot: slots[0], points: 200).allSatisfy { $0 == greenTint },
                "every surviving chunk still reaches T2")
    }
    #expect(adapter.isCaughtUp)
    #expect(adapter.telemetry.state == .settled(.full))

    // close() releases the retained payloads, so a later invalidate finds nothing.
    adapter.close()
    #expect(adapter.invalidateResidentChunks() == 0, "close drops the retained raw chunks")
}
