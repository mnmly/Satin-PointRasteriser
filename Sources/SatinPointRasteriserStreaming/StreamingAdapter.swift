import Foundation
import QuartzCore
import Satin
import SatinPointRasteriser
import SwiftPDAL
import simd

/// Projection-math helper used to convert renderer camera state into the
/// screen-space pixel scale SwiftPDAL's residency scorer expects
/// (``SwiftPDAL/StreamingCameraView/pixelScale``).
///
/// Kept local to the streaming target (rather than the core library) so the
/// core stays free of any streaming-specific vocabulary — see
/// ``StreamingAdapter``'s doc comment for the split rationale.
public enum PointRasteriserStreamingProjection {
    /// Scale-invariant screen-space-pixel factor:
    ///
    /// ```
    /// pixelScale = viewportHeight / (2 · tan(fovY / 2))
    ///            = viewportHeight × 0.5 × projectionMatrix[1][1]
    /// ```
    ///
    /// `projectionMatrix[1][1]` equals `1 / tan(fovY / 2)` for any perspective
    /// matrix; for an orthographic matrix it is `2 / orthoHeight`, so the same
    /// expression yields the depth-independent pixels-per-world-unit scale.
    /// SwiftPDAL's scorer consumes both forms. Using the matrix form avoids
    /// depending on a particular camera type or tracking the FOV separately.
    @inlinable
    public static func screenSpacePixelScale(
        viewportHeight: Float,
        projectionMatrix: simd_float4x4
    ) -> Float {
        viewportHeight * 0.5 * projectionMatrix.columns.1.y
    }
}

/// Why a settled residency target stopped short of full coverage.
///
/// A settled frame is either fully covered or clamped; when clamped, the two
/// causes are independent and can co-occur:
/// * `byBudget` — the driver's byte budget excluded frustum-visible candidates
///   (mirrors ``StreamingAdapter/residencyBudgetLimited``). Raise
///   ``StreamingAdapter/setBudget(bytes:)`` for fuller coverage.
/// * `byPool` — the GPU upload backlog is permanently blocked on a full slot
///   pool (mirrors ``StreamingAdapter/uploadBlockedOnFullPool``). Raise the
///   ``PointRasteriserPointCloud`` slot capacity.
public enum StreamingResidencyCoverage: Equatable, Sendable {
    /// Every wanted chunk for the submitted views is resident and uploaded.
    case full
    /// Settled short of full: the wanted set was clamped. `byBudget` = the
    /// driver's budget excluded frustum-visible candidates; `byPool` = the
    /// upload backlog is blocked on a full slot pool.
    case clamped(byBudget: Bool, byPool: Bool)
}

/// Typed settle state for a streaming residency target — the structured form of
/// ``StreamingAdapter/isCaughtUp`` plus its two clamp flags. Derived purely from
/// existing adapter members; see ``StreamingAdapter/residencyState``.
public enum StreamingResidencyState: Equatable, Sendable {
    /// Still streaming toward the submitted target.
    case streaming
    /// Nothing more will change for the submitted target at the current budget.
    case settled(StreamingResidencyCoverage)
}

/// A non-fatal condition raised by a single ``StreamingAdapter/pump()``.
///
/// Both cases mean "a decoded chunk did not reach the slot pool this tick", and
/// both name the numbers you need to fix it. Read them from
/// ``StreamingAdapter/notices``, which is **per-tick** — see that property for
/// the latching rules.
public enum StreamingNotice: Equatable, Sendable, CustomStringConvertible {
    /// Every slot is occupied and nothing was evicted this tick, so the chunk at
    /// the head of the backlog could not be placed. It stays queued and is
    /// retried on a later tick. Raise the cloud's `slotCapacity` or lower
    /// ``StreamingAdapter/setBudget(bytes:)``.
    case slotPoolFull(capacity: Int)
    /// A single chunk needs more slots than the pool has **in total**, so no
    /// amount of eviction can ever place it: the chunk is **dropped**, not
    /// retried. A pure misconfiguration (pool sized below one chunk); the
    /// latched ``StreamingAdapter/hasEverDroppedOversizedChunk`` records it
    /// because this notice can otherwise flash past in one frame.
    case chunkExceedsPoolCapacity(needed: Int, capacity: Int)

    public var description: String {
        switch self {
        case let .slotPoolFull(capacity):
            "slot pool full (capacity \(capacity)); raise slotCapacity or lower the budget"
        case let .chunkExceedsPoolCapacity(needed, capacity):
            "chunk needs \(needed) slots but pool capacity is \(capacity); raise slotCapacity"
        }
    }
}

/// An immutable, `Sendable` snapshot of the adapter's residency + decode
/// telemetry, replacing the pile of individually-read properties.
///
/// Every field is a copy taken at snapshot time; the struct holds no reference
/// to the adapter. Like the individual telemetry properties it is sourced from,
/// it **must be read on the same thread that calls ``StreamingAdapter/pump()``**
/// (see the threading section of ``StreamingAdapter``'s doc comment) — the
/// underlying counters are mutated by `pump()` without synchronization. Being
/// `Sendable`, a snapshot is the safe way to hand those values to another thread.
public struct StreamingResidencyTelemetry: Sendable {
    /// Typed settle state (``StreamingAdapter/residencyState``).
    public var state: StreamingResidencyState
    /// Slot-pool capacity in whole batches (`cloud.batchCount`).
    public var poolCapacity: Int
    /// Free (unallocated) slots in the pool (`cloud.freeSlotCount`).
    public var freeSlots: Int
    /// Chunks currently resident in the slot pool.
    public var residentChunks: Int
    /// Sum of points across resident chunks.
    public var residentPoints: Int
    /// Resident chunks at depth ≤ `coarsePinnedDepth` (guaranteed-coverage set).
    public var pinnedResidentChunks: Int
    /// Decoded-but-not-yet-uploaded chunks in the GPU upload backlog.
    public var pendingUploadCount: Int
    /// Source decode-pipeline nodes mid-decompress.
    public var decodeInFlight: Int
    /// Source decode-pipeline nodes scheduled but not yet decoding.
    public var decodePendingRequests: Int
    /// Estimated decode throughput in points/second (EMA).
    public var decodedPointsPerSecond: Double
    /// Chunks uploaded to the GPU pool over the adapter's lifetime.
    public var totalChunksUploaded: Int
    /// Chunks evicted (slots freed) over the adapter's lifetime.
    public var totalChunksEvicted: Int
    /// Decoded chunks dropped from the pending queue by pre-upload eviction.
    public var totalPendingDroppedByEviction: Int
    /// Ticks on which a pending chunk could not upload (slot pool full).
    public var starvedTickCount: Int
    /// Non-fatal notices raised by the most recent pump (``StreamingAdapter/notices``).
    /// Empty on a clean tick — **not** a lifetime log.
    public var notices: [StreamingNotice]
    /// Latched counterpart to ``StreamingNotice/chunkExceedsPoolCapacity(needed:capacity:)``
    /// (``StreamingAdapter/hasEverDroppedOversizedChunk``).
    public var hasEverDroppedOversizedChunk: Bool

    /// Only ``StreamingAdapter`` produces snapshots; a consumer reads
    /// ``StreamingAdapter/telemetry`` or combines snapshots with ``merged(_:)``.
    init(
        state: StreamingResidencyState,
        poolCapacity: Int,
        freeSlots: Int,
        residentChunks: Int,
        residentPoints: Int,
        pinnedResidentChunks: Int,
        pendingUploadCount: Int,
        decodeInFlight: Int,
        decodePendingRequests: Int,
        decodedPointsPerSecond: Double,
        totalChunksUploaded: Int,
        totalChunksEvicted: Int,
        totalPendingDroppedByEviction: Int,
        starvedTickCount: Int,
        notices: [StreamingNotice],
        hasEverDroppedOversizedChunk: Bool
    ) {
        self.state = state
        self.poolCapacity = poolCapacity
        self.freeSlots = freeSlots
        self.residentChunks = residentChunks
        self.residentPoints = residentPoints
        self.pinnedResidentChunks = pinnedResidentChunks
        self.pendingUploadCount = pendingUploadCount
        self.decodeInFlight = decodeInFlight
        self.decodePendingRequests = decodePendingRequests
        self.decodedPointsPerSecond = decodedPointsPerSecond
        self.totalChunksUploaded = totalChunksUploaded
        self.totalChunksEvicted = totalChunksEvicted
        self.totalPendingDroppedByEviction = totalPendingDroppedByEviction
        self.starvedTickCount = starvedTickCount
        self.notices = notices
        self.hasEverDroppedOversizedChunk = hasEverDroppedOversizedChunk
    }

    /// Combine one snapshot per adapter into a single scene-wide snapshot — the
    /// shape a HUD wants when several COPC files stream side by side, each with
    /// its own source, pool and adapter.
    ///
    /// Per-field rule, chosen so each merged number keeps the meaning it had for
    /// one adapter:
    /// * **Summed** (they are counts of disjoint things): ``poolCapacity``,
    ///   ``freeSlots``, ``residentChunks``, ``residentPoints``,
    ///   ``pinnedResidentChunks``, ``pendingUploadCount``, ``decodeInFlight``,
    ///   ``decodePendingRequests``, ``decodedPointsPerSecond``,
    ///   ``totalChunksUploaded``, ``totalChunksEvicted``,
    ///   ``totalPendingDroppedByEviction``, ``starvedTickCount``.
    /// * **OR'd**: ``hasEverDroppedOversizedChunk``, and each clamp flag inside
    ///   ``state``.
    /// * **Concatenated, de-duplicated, order-preserving**: ``notices`` (a HUD
    ///   showing one line takes `.first`).
    /// * ``state`` is the **weakest** member state — the scene is only settled
    ///   once every adapter is, and is `.full` only if none is clamped. A single
    ///   `.streaming` adapter makes the merged state `.streaming`.
    ///
    /// An empty input merges to an all-zero, `.settled(.full)` snapshot: nothing
    /// is streaming, so nothing is outstanding.
    public static func merged(_ snapshots: [StreamingResidencyTelemetry]) -> StreamingResidencyTelemetry {
        var out = StreamingResidencyTelemetry(
            state: .settled(.full),
            poolCapacity: 0, freeSlots: 0, residentChunks: 0, residentPoints: 0,
            pinnedResidentChunks: 0, pendingUploadCount: 0, decodeInFlight: 0,
            decodePendingRequests: 0, decodedPointsPerSecond: 0,
            totalChunksUploaded: 0, totalChunksEvicted: 0,
            totalPendingDroppedByEviction: 0, starvedTickCount: 0,
            notices: [], hasEverDroppedOversizedChunk: false
        )
        var anyStreaming = false
        var byBudget = false
        var byPool = false
        for s in snapshots {
            out.poolCapacity += s.poolCapacity
            out.freeSlots += s.freeSlots
            out.residentChunks += s.residentChunks
            out.residentPoints += s.residentPoints
            out.pinnedResidentChunks += s.pinnedResidentChunks
            out.pendingUploadCount += s.pendingUploadCount
            out.decodeInFlight += s.decodeInFlight
            out.decodePendingRequests += s.decodePendingRequests
            out.decodedPointsPerSecond += s.decodedPointsPerSecond
            out.totalChunksUploaded += s.totalChunksUploaded
            out.totalChunksEvicted += s.totalChunksEvicted
            out.totalPendingDroppedByEviction += s.totalPendingDroppedByEviction
            out.starvedTickCount += s.starvedTickCount
            out.hasEverDroppedOversizedChunk = out.hasEverDroppedOversizedChunk || s.hasEverDroppedOversizedChunk
            for notice in s.notices where !out.notices.contains(notice) { out.notices.append(notice) }
            switch s.state {
            case .streaming:
                anyStreaming = true
            case .settled(.full):
                break
            case let .settled(.clamped(b, p)):
                byBudget = byBudget || b
                byPool = byPool || p
            }
        }
        if anyStreaming {
            out.state = .streaming
        } else if byBudget || byPool {
            out.state = .settled(.clamped(byBudget: byBudget, byPool: byPool))
        }
        return out
    }
}

/// One renderer camera plus the viewport it draws into — the adapter's input
/// unit for a residency target.
///
/// Deliberately **not** SwiftPDAL's ``SwiftPDAL/StreamingCameraView``: that is
/// the streaming layer's already-projected form (world position, view-projection
/// matrix, pixel scale), and deriving it from a Satin `Camera` + drawable size is
/// exactly the work this adapter exists to do (see
/// ``PointRasteriserStreamingProjection``). Pass renderer state here; pass
/// `StreamingCameraView` straight to the source if you have already done the
/// projection math yourself.
///
/// Not `Sendable` — `Camera` is a mutable Satin object, and the adapter is
/// single-threaded anyway (see ``StreamingAdapter``).
public struct StreamingView {
    /// The camera whose frustum and position score the wanted set.
    public let camera: Camera
    /// Drawable size in pixels; only `y` (height) feeds the pixel scale.
    public let viewport: SIMD2<Float>

    public init(camera: Camera, viewport: SIMD2<Float>) {
        self.camera = camera
        self.viewport = viewport
    }
}

/// A decoded, packed chunk on its way from the streaming source into the slot
/// pool — SwiftPDAL's ``SwiftPDAL/ResidentChunk`` under this target's own name,
/// so a ``StreamingAdapter/chunkTransform`` reads in adapter vocabulary. Same
/// type, no conversion.
public typealias StreamingChunk = ResidentChunk

public extension RasterBatch {
    /// Reinterpret a streaming batch as the renderer's batch (the two structs are
    /// laid out identically by design; see ``SwiftPDAL/StreamingRasterBatch``).
    /// The `padding3…6` LOD prefix counts are carried across.
    init(_ s: StreamingRasterBatch) {
        self.init(
            min: SIMD3<Float>(s.minX, s.minY, s.minZ),
            max: SIMD3<Float>(s.maxX, s.maxY, s.maxZ),
            numPoints: s.numPoints,
            firstPoint: s.firstPoint,
            fileIndex: s.fileIndex
        )
        state = s.state
        lodCum01 = s.padding3
        lodCum23 = s.padding4
        lodCum45 = s.padding5
        lodCum67 = s.padding6
        padding7 = s.padding7
        padding8 = s.padding8
    }
}

public extension StreamingRasterBatch {
    /// Inverse of ``SatinPointRasteriser/RasterBatch/init(_:)`` — needed when a
    /// ``StreamingAdapter/chunkTransform`` re-packs a chunk with the core
    /// library's packer (which emits `RasterBatch`) and must hand back a
    /// ``StreamingChunk``.
    init(_ b: RasterBatch) {
        self.init(
            state: b.state,
            min: SIMD3<Float>(b.minX, b.minY, b.minZ),
            max: SIMD3<Float>(b.maxX, b.maxY, b.maxZ),
            numPoints: b.numPoints,
            firstPoint: b.firstPoint,
            fileIndex: b.fileIndex
        )
        padding3 = b.lodCum01
        padding4 = b.lodCum23
        padding5 = b.lodCum45
        padding6 = b.lodCum67
        padding7 = b.padding7
        padding8 = b.padding8
    }
}

/// Bridges a SwiftPDAL `StreamingPointCloudSource` to a
/// `PointRasteriserPointCloud` slot pool.
///
/// ### Threading — single-threaded by contract, not by isolation
/// `StreamingAdapter` is **not** thread-safe and carries no actor isolation on
/// purpose: ``update(camera:viewport:)`` is designed to be called from whatever
/// thread owns the frame, which for a host driving Metal off a `CVDisplayLink`
/// or `MTKViewDelegate` is the render thread, not the main actor. Annotating it
/// `@MainActor` would force such a host into a hop on the hottest path.
///
/// The contract instead: **one thread owns an adapter instance.** Every call
/// (``submit(camera:viewport:)``, ``pump()``, ``close()``, the tuning knobs) and
/// every telemetry read (``telemetry``, ``notices``, ``residencyState``, the
/// individual counters) must happen on that one thread — none of the state is
/// synchronized, and `pump()` mutates all of it. ``chunkTransform``,
/// ``onChunkResident`` and ``onChunkEvicted`` are all invoked on that same
/// thread, inside `pump()`. Different adapters may be owned by
/// different threads. Snapshot with ``telemetry`` (it is `Sendable`) to hand
/// values to another thread.
///
/// The renderer package stays free of PDAL/lazperf; this adapter is the glue
/// layer where the streaming driver and the GPU residency pool meet.
///
/// ### Fill strategy (fixes the "missing blocks / never fill" class)
/// * **Coarse pin (source-native)** — pinning is now owned by SwiftPDAL via
///   ``SwiftPDAL/StreamingOptions/alwaysResidentDepth``: nodes at depth ≤ D are
///   loaded coarse-first, never appear in an eviction delta, are re-admission
///   de-duplicated, and are charged against the byte budget. COPC's full density
///   at any point is the union of a node and its ancestors, so a handful of
///   shallow nodes blanket the whole scene at low density → "black blocks"
///   become "briefly coarse". The adapter just applies the source's deltas; set
///   ``coarsePinnedDepth`` to mirror the option so the pinned-coverage telemetry
///   is accurate. **Budget note:** because pins now count against the budget,
///   size ``setBudget(bytes:)`` to comfortably exceed the pinned footprint (the
///   pinned coarse set is a negligible fraction of the points, so the default
///   budgets clear it easily).
/// * **Throughput** — decoded chunks are uploaded per tick (memcpy into the slot
///   pool) until either ``maxUploadBytesPerTick`` bytes have been copied or
///   ``maxChunkUploadsPerTick`` chunks have been taken, whichever comes first;
///   at least one chunk always goes through so progress can never stall. The
///   source is polled only while that backlog is a few ticks deep, so a decode
///   that outruns the upload budget queues in the source, not here. The
///   byte budget is what actually bounds the render-thread hitch — chunk *count*
///   says nothing about copy cost, since a chunk's payload scales with its point
///   count. Uploads are de-duplicated and slot-full requests are retried on
///   later ticks.
/// * **Slot-granularity starvation guard** — small leaf nodes each occupy a
///   whole slot, so the GPU slot pool can fill long before the source's *byte*
///   budget does. ``starvedTickCount`` surfaces this so a caller can size
///   ``PointRasteriserPointCloud`` slot capacity by node count.
public final class StreamingAdapter {
    private let source: any StreamingPointCloudSource
    private let cloud: PointRasteriserPointCloud
    private var slotsByChunk: [ChunkID: [Int]] = [:]
    private var pendingAdds: [ResidentChunk] = []
    private var pendingCursor: Int = 0

    /// Pre-transform chunks kept alive for ``invalidateResidentChunks()``, one
    /// per **uploaded** chunk. Only populated while ``retainsRawChunks`` is on.
    private var retainedChunks: [ChunkID: ResidentChunk] = [:]
    /// Resident chunk ids queued for re-processing by ``invalidateResidentChunks()``.
    /// A re-enqueued copy of each sits in ``pendingAdds``; membership here is what
    /// tells the upload drain "this is a re-process, not a duplicate".
    private var invalidatedChunks: Set<ChunkID> = []

    /// Octree depth (inclusive) treated as "pinned" **for telemetry only** —
    /// used to count ``pinnedResidentChunks`` (the guaranteed-coverage set).
    /// Set this to mirror the source's
    /// ``SwiftPDAL/StreamingOptions/alwaysResidentDepth``; the actual pinning is
    /// enforced by the source (which never evicts pinned nodes), so this value
    /// no longer drives any residency decision. `-1` = no pinning.
    public var coarsePinnedDepth: Int = 2 {
        didSet {
            guard coarsePinnedDepth != oldValue else { return }
            recomputePinnedResidentChunks()
        }
    }

    /// Max decoded chunks uploaded to the slot pool per ``update(camera:viewport:)``.
    /// A secondary cap: ``maxUploadBytesPerTick`` is the limit that actually
    /// bounds the hitch. Both apply; whichever is reached first stops the drain.
    /// `Int.max` defers entirely to the byte budget.
    public var maxChunkUploadsPerTick: Int = 128

    /// Max **payload bytes** memcpy'd into the slot pool per ``pump()`` — the
    /// bound that actually caps the render-thread upload hitch, since a chunk's
    /// copy cost scales with its point count (17 B/point) and not with the chunk
    /// count. Measured against the chunks' own blob sizes as the backlog drains;
    /// the tick stops once the budget is exceeded, but **at least one chunk is
    /// always admitted**, so an oversized chunk can never stall the backlog.
    /// `Int.max` defers entirely to ``maxChunkUploadsPerTick``.
    ///
    /// The default is sized so that uploading keeps pace with decoding: on a
    /// 1.7 B-point file a view filled in 4–7 s at 16 MiB against 13–23 s at
    /// 4 MiB, for about 2 ms more in the heaviest tick. Lower it if those ticks
    /// show up as dropped frames.
    public var maxUploadBytesPerTick: Int = 16 * 1024 * 1024

    // MARK: - Telemetry (read on the pump thread)

    /// Chunks currently resident in the slot pool.
    public private(set) var residentChunks: Int = 0
    /// Sum of points across resident chunks (mirrors `cloud.residentPointCount`).
    public private(set) var residentPoints: Int = 0
    /// Resident chunks at depth ≤ ``coarsePinnedDepth`` — the source-pinned
    /// guaranteed-coverage set (only meaningful when the mirror value is set).
    ///
    /// Maintained incrementally at chunk add/remove (and recomputed when
    /// ``coarsePinnedDepth`` changes) rather than by walking the resident map
    /// every ``pump()``.
    public private(set) var pinnedResidentChunks: Int = 0
    /// Decoded-but-not-yet-uploaded chunks in the adapter's **GPU upload**
    /// backlog (distinct from the source's decode queue — see ``decodePendingRequests``).
    public var pendingUploadCount: Int { pendingAdds.count - pendingCursor }
    /// Source decode-pipeline back-pressure: nodes scheduled but not yet
    /// decoding (from ``SwiftPDAL/StreamingDecodeStats/pendingRequests``).
    public private(set) var decodePendingRequests: Int = 0
    /// Source decode-pipeline nodes mid-decompress (from
    /// ``SwiftPDAL/StreamingDecodeStats/inFlightDecodes``).
    public private(set) var decodeInFlight: Int = 0
    /// Chunks uploaded to the GPU pool over the adapter's lifetime.
    public private(set) var totalChunksUploaded: Int = 0
    /// Chunks evicted (slots freed) over the adapter's lifetime.
    public private(set) var totalChunksEvicted: Int = 0
    /// Decoded chunks dropped from the pending queue because the source evicted
    /// them before they were uploaded (camera moved on) — lost refinement.
    public private(set) var totalPendingDroppedByEviction: Int = 0
    /// Ticks on which a pending chunk could not upload because the slot pool was
    /// full (no eviction to free a slot).
    public private(set) var starvedTickCount: Int = 0
    /// `true` while the upload backlog is blocked on a full slot pool (the last
    /// ``pump()`` broke on "no free slot" rather than draining or hitting the
    /// per-tick cap). With the source settled this state is permanent — nothing
    /// will be evicted to free a slot — so ``isCaughtUp`` treats the placeable
    /// set as complete instead of waiting forever. See ``isCaughtUp``.
    ///
    /// Strictly a property of the most recent tick: a `pump()` with nothing
    /// pending (or that drains cleanly), and ``close()``, all clear it.
    public private(set) var uploadBlockedOnFullPool: Bool = false
    /// Estimated decode throughput in points/second (EMA of the source's
    /// monotonic ``SwiftPDAL/StreamingDecodeStats/decodedPoints``).
    public private(set) var decodedPointsPerSecond: Double = 0

    /// Non-fatal notices raised by the **most recent** ``pump()``, empty if that
    /// tick was clean. Cleared at the top of every `pump()` and by ``close()``,
    /// so a one-off squeeze can't pin a stale warning on a per-frame HUD forever
    /// — read it as "what happened on the last tick", never as a lifetime log.
    /// Distinct notices from one tick are collected in the order they occurred;
    /// duplicates are collapsed.
    ///
    /// For the lifetime view, use ``starvedTickCount`` (cumulative) and
    /// ``hasEverDroppedOversizedChunk`` (latched).
    public private(set) var notices: [StreamingNotice] = []

    /// Latched: `true` once any chunk has been **dropped** for needing more slots
    /// than the whole pool holds (``StreamingNotice/chunkExceedsPoolCapacity(needed:capacity:)``).
    ///
    /// The per-tick notice exists for that case too, but it can flash past in a
    /// single frame and never recur once the source stops offering the node —
    /// leaving a permanently under-covered scene with nothing on the HUD to
    /// explain it. Unlike ``notices`` this never clears (not even on ``close()``):
    /// it records a misconfiguration of the pool, which closing does not fix.
    public private(set) var hasEverDroppedOversizedChunk: Bool = false

    /// Called on each decoded chunk just before its batches are uploaded,
    /// returning the chunk to upload in its place — or `nil` to **drop** it.
    ///
    /// This is the seam for out-of-core per-chunk processing (recolour, filter,
    /// decimate, displace) without forking the adapter. The returned chunk is
    /// what actually reaches the pool, so it may differ from the input in:
    /// * **blob contents** — recolour or move points in place;
    /// * **point count and batch layout** — a decimating transform returns fewer
    ///   points with rewritten `batches` (each batch's `firstPoint`/`numPoints`
    ///   index into the *returned* blobs). Slot demand, the free-slot check and
    ///   the per-tick byte budget are all measured **after** the transform, so a
    ///   transform that halves a chunk really does halve its cost here.
    ///
    /// Dropping (`nil`) uploads nothing and consumes no slot; the chunk is
    /// discarded rather than retried, and ``isCaughtUp`` still settles normally.
    ///
    /// Residency bookkeeping keys on the **original** chunk's `id` regardless of
    /// what the transform returns, so the source's later eviction of that node
    /// still frees the right slots — a transform is free to leave `id` alone.
    ///
    /// - Important: runs on the pump thread, inline in ``update(camera:viewport:)``
    ///   / ``pump()``, once per chunk. Keep it fast or the frame hitches; heavy
    ///   work (a GPU graph evaluation, a re-pack) belongs on your own queue,
    ///   feeding results back through a cheap lookup here. The number of chunks
    ///   passed to it per tick is bounded by ``maxChunkUploadsPerTick``.
    public var chunkTransform: ((StreamingChunk) -> StreamingChunk?)?

    // MARK: - Chunk lifecycle (consumer side tables)

    /// Called immediately after a chunk's batches land in the slot pool, with the
    /// chunk **as uploaded** (post-``chunkTransform``) and the slot indices it now
    /// occupies, in batch order — `slots[i]` holds `chunk.batches[i]`.
    ///
    /// This is the hook for a consumer side table: a host that computes per-chunk
    /// data inside ``chunkTransform`` (an evaluated attribute set, a recompaction
    /// permutation) needs to know *which slots* that data ended up behind, and the
    /// slots are only assigned after the transform has returned. Pair it with
    /// ``onChunkEvicted`` to drop the entry again, and the side table stays exactly
    /// in step with the pool without duplicating the adapter's bookkeeping.
    ///
    /// Fires only for chunks that actually reached the pool: never for a chunk the
    /// transform dropped, filtered to nothing, or that the pool rejected.
    ///
    /// The residency key is the **source's** chunk id — the same id
    /// ``onChunkEvicted`` will later deliver. `chunkTransform` is contractually
    /// required to leave `id` alone, so `chunk.id` *is* that key; a transform that
    /// rewrites `id` breaks the pairing (and the adapter's own eviction handling).
    ///
    /// - Important: runs on the pump thread, inline in ``pump()``. Keep it cheap —
    ///   a dictionary insert, not a rebuild. If your table is read from another
    ///   thread, guard it yourself; the adapter holds no lock.
    public var onChunkResident: ((_ chunk: StreamingChunk, _ slots: [Int]) -> Void)?

    /// Called when a resident chunk's slots are released, so a consumer side table
    /// can drop its entry. Fires in exactly three situations:
    ///
    /// * the source evicted the node (the camera moved on);
    /// * ``invalidateResidentChunks()`` retired the resident copy so it can be
    ///   re-processed — in which case ``onChunkResident`` fires again for the same
    ///   id once the re-processed chunk lands (possibly on a later tick, and *not
    ///   at all* if the new transform now drops it);
    /// * a re-process freed the slots but the pool could not take the new payload,
    ///   which parks the chunk for a later tick.
    ///
    /// Never fires for a chunk that was decoded but never uploaded, and **not** on
    /// ``close()`` (a closed adapter leaves the pool's contents alone).
    ///
    /// - Important: runs on the pump thread, inline in ``pump()``, like
    ///   ``onChunkResident``.
    public var onChunkEvicted: ((_ id: ChunkID) -> Void)?

    // MARK: - Re-processing the resident set

    /// Keep each streamed chunk's **pre-transform** payload alive so
    /// ``invalidateResidentChunks()`` can re-run ``chunkTransform`` over the
    /// resident set without re-streaming from disk. Off by default.
    ///
    /// Retention follows the **source's** resident set, not the pool's: a chunk
    /// the current transform filtered to nothing is retained too, so relaxing the
    /// filter and invalidating brings it back. A retained payload is released when
    /// the source evicts that node (or on ``close()``).
    ///
    /// **Why this is opt-in, and what it costs.** SwiftPDAL's driver deliberately
    /// does not retain decoded payloads (its residency bookkeeping holds ids and
    /// tick counters only — retaining them "duplicated the entire resident set in
    /// host memory"), and the source protocol offers no re-delivery of an
    /// already-published chunk. So the only way to re-process a resident chunk
    /// without a round trip through the decoder is for *someone* to hold the raw
    /// bytes, and this flag makes the adapter that someone — in one place, with
    /// the eviction bookkeeping already correct. Expect roughly the streaming byte
    /// budget in extra host memory (~17 B/point over the resident set, plus any
    /// `extraScalars`); the GPU-side cost is unchanged.
    ///
    /// Turning it **off** frees everything retained so far. Turning it **on** does
    /// not retroactively capture chunks that have already streamed in — only
    /// chunks that pass through the upload drain from then on are retained, and
    /// ``invalidateResidentChunks()`` silently skips the rest. Set it before the
    /// first ``pump()`` if you want the whole resident set covered.
    public var retainsRawChunks: Bool = false {
        didSet {
            guard retainsRawChunks != oldValue, !retainsRawChunks else { return }
            retainedChunks.removeAll()
        }
    }

    /// Resident chunks still waiting to be re-processed after
    /// ``invalidateResidentChunks()``. Drains to zero as ``pump()`` works through
    /// the re-enqueued backlog; also included in ``pendingUploadCount``.
    public var pendingReprocessCount: Int { invalidatedChunks.count }

    /// The slot indices a resident chunk occupies, in batch order (`slots[i]`
    /// holds `batches[i]`), or `nil` if the chunk is not resident.
    ///
    /// The pull-based counterpart to ``onChunkResident``: use the callback to
    /// maintain a table, use this for a one-off query (mapping a picked slot back
    /// to its chunk, sizing a debug overlay). Read on the pump thread.
    public func slots(for id: ChunkID) -> [Int]? { slotsByChunk[id] }

    /// Every chunk currently occupying slots in the pool. Read on the pump thread.
    public var residentChunkIDs: Set<ChunkID> { Set(slotsByChunk.keys) }

    /// Re-run the current ``chunkTransform`` over every retained chunk and replace
    /// what each one has in the pool — a graph/parameter edit re-colouring or
    /// re-filtering the visible cloud, with **no re-streaming from disk**.
    ///
    /// Requires ``retainsRawChunks``; with retention off this is a **no-op** that
    /// returns `0` (there is nothing to re-run the transform *on* — see that
    /// property for why the adapter cannot recover the bytes otherwise).
    ///
    /// "Retained" is a superset of "resident": a chunk the previous transform
    /// filtered to nothing is re-run too, and re-appears if the new transform
    /// keeps it. Chunks still waiting their *first* upload are skipped — they will
    /// run the current transform when their turn comes anyway.
    ///
    /// Work is spread over subsequent ``pump()`` calls: each invalidated chunk is
    /// re-enqueued into the ordinary upload backlog, so ``maxUploadBytesPerTick``
    /// and ``maxChunkUploadsPerTick`` pace the re-upload exactly as they pace a
    /// fresh stream — invalidating a large resident set morphs it across frames
    /// instead of hitching one. Nothing changes on the GPU until you pump.
    ///
    /// Per chunk, on the tick it comes up: its old slots are freed and
    /// ``onChunkEvicted`` fires, then the transform runs and — if it returns a
    /// payload — the result is uploaded and ``onChunkResident`` fires with the new
    /// slots. A transform that now drops the chunk simply leaves it gone.
    ///
    /// If the source evicts a chunk while its re-process is still queued, the
    /// eviction wins: the queued copy is discarded, its retained bytes are
    /// released, and `onChunkEvicted` fires once (not twice). Calling this again
    /// before the queue drains is safe — chunks already queued are not enqueued
    /// twice, and any chunk still waiting picks up whatever `chunkTransform` is
    /// installed when its turn comes, so the last edit wins.
    ///
    /// - Returns: how many resident chunks were queued for re-processing.
    @discardableResult
    public func invalidateResidentChunks() -> Int {
        guard retainsRawChunks, !retainedChunks.isEmpty else { return 0 }
        // Chunks still waiting their *first* upload must not be enqueued a second
        // time — they will run the current transform when their turn comes, so
        // they are already up to date by construction.
        let stillPending = Set(pendingAdds[pendingCursor...].lazy.map(\.id))
        var queued = 0
        for (id, raw) in retainedChunks {
            guard !invalidatedChunks.contains(id), !stillPending.contains(id) else { continue }
            invalidatedChunks.insert(id)
            pendingAdds.append(raw)
            queued += 1
        }
        return queued
    }

    private var lastDecodedPoints: UInt64 = 0
    /// Monotonic timestamp (`CACurrentMediaTime`) of the last decode-rate sample.
    /// Monotonic rather than `Date()` so a wall-clock adjustment can't produce a
    /// nonsensical `dt` (and it is the cheaper read on the per-frame path).
    private var lastDecodeSampleTime: CFTimeInterval?

    public init(source: any StreamingPointCloudSource, cloud: PointRasteriserPointCloud) {
        self.source = source
        self.cloud = cloud
    }

    /// Rebuild ``pinnedResidentChunks`` from the resident map — only needed when
    /// ``coarsePinnedDepth`` changes; adds/removes maintain it incrementally.
    private func recomputePinnedResidentChunks() {
        pinnedResidentChunks = coarsePinnedDepth < 0
            ? 0
            : slotsByChunk.keys.reduce(0) { $1.depth <= coarsePinnedDepth ? $0 + 1 : $0 }
    }

    /// Whether a chunk counts toward the pinned-coverage telemetry.
    private func isPinnedDepth(_ id: ChunkID) -> Bool {
        coarsePinnedDepth >= 0 && id.depth <= coarsePinnedDepth
    }

    /// Forwards a byte budget hint to the underlying source.
    public func setBudget(bytes: Int) { source.setBudget(bytes) }

    /// Live-retune the residency scorer's target on-screen node size (smaller =
    /// more detail). Re-scores on the next pass; resident chunks are untouched.
    public func setTargetChunkScreenSize(_ pixels: Float) { source.setTargetChunkScreenSize(pixels) }

    /// Change the priority of the source's decode workers.
    ///
    /// SwiftPDAL starts them at `.utility`, which keeps them off the fastest
    /// cores so they cannot compete with a render loop; a view then takes about
    /// twice as long to stream in. ``pump()`` bounds its per-frame work whatever
    /// the decode rate, so an interactive host can usually raise this to
    /// `.userInitiated`. Check frame pacing on the smallest machine you target.
    /// - Parameter priority: New priority for the decode workers.
    public func setDecodePriority(_ priority: TaskPriority) { source.setDecodeWorkerPriority(priority) }

    /// Per-frame tick. Submits the latest camera view and applies the driver's
    /// delta, uploading decoded chunks into the slot pool.
    public func update(camera: Camera, viewport: SIMD2<Float>) {
        submit(camera: camera, viewport: viewport)
        pump()
    }

    /// Multi-view per-frame tick — ``submit(views:)`` then ``pump()``, the
    /// counterpart of ``update(camera:viewport:)`` for a multi-projection frame.
    public func update(views: [StreamingView]) {
        submit(views: views)
        pump()
    }

    /// Build a ``SwiftPDAL/StreamingCameraView`` from a renderer camera + drawable
    /// size and submit it as the residency target (single-view). Split out of
    /// ``update(camera:viewport:)`` so a caller can drive the target and the
    /// upload pump independently (e.g. an offline "pump until resident" loop).
    public func submit(camera: Camera, viewport: SIMD2<Float>) {
        source.submit(view: cameraView(camera, viewport: viewport))
    }

    /// Submit the **union** of several camera views as the residency target —
    /// for a multi-projection frame (CAVE walls + floor, stereo eyes) or camera-
    /// path look-ahead. A node is wanted if any view sees it, at the detail the
    /// best-placed view needs. Size the budget to hold the union;
    /// ``residencyBudgetLimited`` reports when it doesn't. See
    /// ``SwiftPDAL/StreamingPointCloudSource/submit(views:)``.
    public func submit(views: [StreamingView]) {
        source.submit(views: views.map { cameraView($0.camera, viewport: $0.viewport) })
    }

    private func cameraView(_ camera: Camera, viewport: SIMD2<Float>) -> StreamingCameraView {
        StreamingCameraView(
            position: camera.worldPosition,
            viewProjection: camera.projectionMatrix * camera.viewMatrix,
            pixelScale: PointRasteriserStreamingProjection.screenSpacePixelScale(
                viewportHeight: viewport.y,
                projectionMatrix: camera.projectionMatrix
            )
        )
    }

    /// `true` once the frame is fully streamed in: every wanted chunk (for the
    /// submitted view/views at the current budget) is resident on the driver
    /// **and** uploaded into this adapter's slot pool. Read after ``pump()`` to
    /// drive a pre-roll loop. Independent of ``residencyBudgetLimited`` — a
    /// budget-clamped frame still becomes "caught up" once the clamped set is in.
    ///
    /// **Slot-granularity overflow:** the driver clamps its wanted set by *bytes*
    /// (charging each node its actual point count) while the slot pool is sized
    /// in whole batches, so a settled in-budget wanted set can need more GPU
    /// slots than the pool has — every small/partial node occupies a full slot.
    /// Once the source is settled no eviction will ever free a slot, so that
    /// overflow is permanently un-placeable. Treat it like the budget clamp:
    /// caught up once everything *placeable* is uploaded
    /// (``uploadBlockedOnFullPool``), rather than stalling forever.
    ///
    /// Reimplemented in terms of ``residencyState`` — provably identical to the
    /// original `source.isResidencySettled && (pendingUploadCount == 0 ||
    /// uploadBlockedOnFullPool)`, since ``residencyState`` returns a `.settled`
    /// case under **exactly** that condition and `.streaming` otherwise.
    public var isCaughtUp: Bool {
        if case .settled = residencyState { return true }
        return false
    }

    /// Typed settle state for the submitted residency target — the structured
    /// counterpart to ``isCaughtUp`` and its two clamp flags. Derived **only**
    /// from existing members, so `isCaughtUp == (residencyState is .settled)`
    /// holds for every input combination. Read after ``pump()``.
    ///
    /// The mapping:
    /// * source not settled, **or** an upload backlog remains that is *not*
    ///   pool-blocked → ``StreamingResidencyState/streaming``;
    /// * settled with no clamping →
    ///   ``StreamingResidencyState/settled(_:)`` of ``StreamingResidencyCoverage/full``;
    /// * settled but clamped by budget and/or a full pool →
    ///   `.settled(.clamped(byBudget:byPool:))` carrying
    ///   ``residencyBudgetLimited`` and ``uploadBlockedOnFullPool`` respectively.
    ///
    /// **Pool-clamp scenario (`.settled(.clamped(byPool: true))`):** the driver
    /// clamps its wanted set by *bytes* (charging each node its actual point
    /// count) while the slot pool allocates *whole batches*, so a settled,
    /// in-budget wanted set can need more slots than the pool has — every small
    /// or partial node still consumes a full slot. Once the source is settled no
    /// eviction will free a slot, so the overflow is permanently un-placeable and
    /// ``pump()`` leaves ``uploadBlockedOnFullPool`` set. This case is the typed
    /// signal for that condition, which was previously visible only as a
    /// ``pendingUploadCount`` stuck above zero with no further progress.
    public var residencyState: StreamingResidencyState {
        guard source.isResidencySettled,
              pendingUploadCount == 0 || uploadBlockedOnFullPool
        else { return .streaming }

        if residencyBudgetLimited || uploadBlockedOnFullPool {
            return .settled(.clamped(
                byBudget: residencyBudgetLimited,
                byPool: uploadBlockedOnFullPool
            ))
        }
        return .settled(.full)
    }

    /// A single `Sendable` snapshot of the current residency + decode telemetry,
    /// replacing ad-hoc string-formatting of the individual properties. Same
    /// threading rule as those properties: read on the thread that calls
    /// ``pump()``. Combine snapshots from several adapters with
    /// ``StreamingResidencyTelemetry/merged(_:)``.
    public var telemetry: StreamingResidencyTelemetry {
        StreamingResidencyTelemetry(
            state: residencyState,
            poolCapacity: cloud.batchCount,
            freeSlots: cloud.freeSlotCount,
            residentChunks: residentChunks,
            residentPoints: residentPoints,
            pinnedResidentChunks: pinnedResidentChunks,
            pendingUploadCount: pendingUploadCount,
            decodeInFlight: decodeInFlight,
            decodePendingRequests: decodePendingRequests,
            decodedPointsPerSecond: decodedPointsPerSecond,
            totalChunksUploaded: totalChunksUploaded,
            totalChunksEvicted: totalChunksEvicted,
            totalPendingDroppedByEviction: totalPendingDroppedByEviction,
            starvedTickCount: starvedTickCount,
            notices: notices,
            hasEverDroppedOversizedChunk: hasEverDroppedOversizedChunk
        )
    }

    /// Whether the driver's wanted set was clamped by the byte budget with
    /// frustum-visible candidates left out. Read alongside ``isCaughtUp`` to
    /// decide whether to raise ``setBudget(bytes:)`` for full coverage. See
    /// ``SwiftPDAL/StreamingPointCloudSource/residencyBudgetLimited``.
    public var residencyBudgetLimited: Bool { source.residencyBudgetLimited }

    /// GPU payload bytes for the whole file (`totalPoints × bytesPerPoint`) — the
    /// natural ceiling for a budget auto-raise: at this budget every node is
    /// wanted (whole-file mode), so ``residencyBudgetLimited`` can no longer be
    /// true. A pre-roll raising the budget to cover a multi-view union never
    /// needs to exceed it.
    public var totalPayloadBytes: Int {
        Int(source.info.totalPoints) * source.info.bytesPerPoint
    }

    /// Poll the driver's residency delta and upload decoded chunks into the slot
    /// pool. This is ``update(camera:viewport:)`` minus the camera submit, so a
    /// pre-roll can `submit(...)` once and then `pump()` repeatedly (yielding to
    /// let decode workers run) until ``isCaughtUp``.
    public func pump() {
        // Both are "this tick only" signals: a transient squeeze must not pin a
        // stale notice (or a stale pool-blocked verdict, which `residencyState`
        // reads) across every later frame. Re-established below if still true.
        notices.removeAll(keepingCapacity: true)
        let wasBlockedOnFullPool = uploadBlockedOnFullPool
        uploadBlockedOnFullPool = false

        // Decode telemetry from the source's authoritative, thread-safe stats.
        // decodedPoints is monotonic → rate = Δpoints / Δt (EMA-smoothed).
        let stats = source.decodeStats()
        decodePendingRequests = stats.pendingRequests
        decodeInFlight = stats.inFlightDecodes
        let now = CACurrentMediaTime()
        if let last = lastDecodeSampleTime {
            let dt = now - last
            if dt > 0.05, stats.decodedPoints >= lastDecodedPoints {
                let inst = Double(stats.decodedPoints - lastDecodedPoints) / dt
                decodedPointsPerSecond = decodedPointsPerSecond == 0 ? inst : decodedPointsPerSecond * 0.8 + inst * 0.2
                lastDecodedPoints = stats.decodedPoints
                lastDecodeSampleTime = now
            }
        } else {
            lastDecodedPoints = stats.decodedPoints
            lastDecodeSampleTime = now
        }

        // Take more from the source only while the backlog is a few ticks deep.
        // Decode can outrun the upload budget many times over; chunks left with
        // the source cost nothing here, and it drops the ones the camera has
        // left before they ever reach this thread. A full pool is the exception:
        // only an eviction can unblock it, and evictions arrive in the delta.
        let delta = backlogHasRoom || wasBlockedOnFullPool ? source.pollLatest() : nil
        guard delta != nil || pendingCursor < pendingAdds.count else { return }

        var dirty = false
        if let delta {
            // Apply evictions. Pinned (coarse) nodes never appear in `removed`
            // — the source enforces that — so no special-casing here.
            var slotsToFree: [Int] = []
            var evictedIDs: [ChunkID] = []
            for id in delta.removed {
                // Eviction always wins over a queued re-process: drop the retained
                // bytes and the invalidation mark here, and the re-enqueued copy
                // below with the rest of the pending backlog. The chunk is gone,
                // so `onChunkEvicted` fires once and never comes back on its own.
                retainedChunks.removeValue(forKey: id)
                invalidatedChunks.remove(id)
                if let slots = slotsByChunk.removeValue(forKey: id) {
                    slotsToFree.append(contentsOf: slots)
                    totalChunksEvicted += 1
                    if isPinnedDepth(id) { pinnedResidentChunks -= 1 }
                    evictedIDs.append(id)
                }
            }
            if !delta.removed.isEmpty {
                if pendingCursor > 0 {
                    pendingAdds.removeFirst(pendingCursor)
                    pendingCursor = 0
                }
                // Drop still-pending chunks the source evicted before upload.
                let removedIDs = Set(delta.removed)
                let before = pendingAdds.count
                pendingAdds.removeAll { removedIDs.contains($0.id) }
                totalPendingDroppedByEviction += before - pendingAdds.count
            }
            if !slotsToFree.isEmpty {
                cloud.removeBatches(slots: slotsToFree, commit: false)
                dirty = true
            }
            // After the pool is consistent, so a callback observing the cloud sees
            // the freed slots rather than a half-applied delta.
            if let onChunkEvicted {
                for id in evictedIDs { onChunkEvicted(id) }
            }
            pendingAdds.append(contentsOf: delta.added)
        }

        // Upload decoded chunks, de-duplicating against the resident set. Bounded
        // by bytes (the real hitch cost) with the chunk count as a secondary cap;
        // the first chunk of a tick always goes through so an oversized chunk
        // can't park the backlog forever.
        // `processed` counts chunks this tick's work was actually spent on —
        // uploads plus transform-drops. With no `chunkTransform` it equals the
        // upload count, so the cap behaves exactly as it did before the hook;
        // with one, a run of dropped chunks can't spin user code over the whole
        // backlog in a single frame.
        var processed = 0
        var uploadedBytes = 0
        var starvedThisTick = false
        while processed < maxChunkUploadsPerTick, pendingCursor < pendingAdds.count {
            if processed > 0, uploadedBytes >= maxUploadBytesPerTick { break }
            let queued = pendingAdds[pendingCursor]

            // Clear the invalidation mark as soon as the chunk is picked up: from
            // here on it is mid-flight, not queued, whatever happens to it below.
            // (An invalidated chunk need not be resident — the previous transform
            // may have filtered it to nothing — in which case there is nothing to
            // retire and the ordinary upload path is exactly right.)
            let isReprocess = invalidatedChunks.remove(queued.id) != nil
            if let residentSlots = slotsByChunk[queued.id] {
                // Already resident (a pinned chunk the source re-admitted, or a
                // dup). Keyed on the source's id, so this is decided before (and
                // independently of) any transform.
                guard isReprocess else {
                    pendingCursor += 1
                    continue
                }
                // A re-process (``invalidateResidentChunks()``). Retire the
                // resident copy *now* and then fall through to the ordinary
                // upload path, so the free-slot check, the oversize drop, the
                // byte budget and the notices all behave identically to a first
                // upload. If the pool can't take the new payload the chunk simply
                // parks at the cursor as a non-resident pending chunk — no slots
                // and no side-table entry are left stranded either way.
                slotsByChunk.removeValue(forKey: queued.id)
                if isPinnedDepth(queued.id) { pinnedResidentChunks -= 1 }
                cloud.removeBatches(slots: residentSlots, commit: false)
                dirty = true
                onChunkEvicted?(queued.id)
            }

            // Retain the pre-transform bytes *before* the transform runs, so a
            // chunk the current transform filters to nothing is still re-runnable
            // later (relax the filter, invalidate, and it comes back). Retention
            // therefore tracks the chunks the source has published and not yet
            // evicted — not merely the ones currently occupying slots.
            if retainsRawChunks { retainedChunks[queued.id] = queued }

            // Per-chunk processing seam. A `nil` return drops the chunk: no
            // slots taken, nothing uploaded, not retried.
            var chunk = queued
            if let chunkTransform {
                guard let transformed = chunkTransform(queued) else {
                    pendingCursor += 1
                    processed += 1
                    continue
                }
                chunk = transformed
            }

            let batches = chunk.batches.map(RasterBatch.init)
            guard !batches.isEmpty else {
                // A transform that filtered every point away — same as a drop.
                pendingCursor += 1
                processed += 1
                continue
            }
            if cloud.freeSlotCount < batches.count {
                if batches.count > cloud.batchCount {
                    raise(.chunkExceedsPoolCapacity(needed: batches.count, capacity: cloud.batchCount))
                    hasEverDroppedOversizedChunk = true
                    pendingCursor += 1
                    continue
                }
                // Enough slots were freed, but a frame already encoded may still
                // read them. They come back within a frame or two; the pool is
                // not full, so wait without reporting starvation.
                if cloud.freeSlotCount + cloud.reclaimingSlotCount >= batches.count { break }
                // Pool full, no slot free this tick. Leave the chunk at the
                // cursor for a later tick (retried when an eviction frees a
                // slot or the camera moves). Record starvation for telemetry.
                raise(.slotPoolFull(capacity: cloud.batchCount))
                starvedThisTick = true
                break
            }
            pendingCursor += 1
            // The free-slot count was just checked and every blob comes sized to
            // the chunk's own batch metadata, so the only way this throws is a
            // `chunkTransform` returning a chunk whose batches and blobs
            // disagree. Skip that chunk with a notice rather than trapping the
            // render thread on a caller's bug.
            guard let slots = try? cloud.addBatches(
                positionsXYZLow: chunk.xyzLow,
                positionsXYZMed: chunk.xyzMed,
                positionsXYZHigh: chunk.xyzHigh,
                colors: chunk.colors,
                levels: chunk.levels,
                batches: batches,
                commit: false
            ) else {
                assertionFailure("StreamingAdapter: addBatches rejected chunk \(queued.id) — a chunkTransform returned inconsistent batches/blobs")
                processed += 1
                continue
            }
            slotsByChunk[queued.id] = slots
            if isPinnedDepth(queued.id) { pinnedResidentChunks += 1 }
            totalChunksUploaded += 1
            dirty = true
            processed += 1
            onChunkResident?(chunk, slots)
            // Post-transform sizes: what was actually memcpy'd this tick.
            uploadedBytes += chunk.xyzLow.count + chunk.xyzMed.count + chunk.xyzHigh.count
                + chunk.colors.count + chunk.levels.count
        }
        if starvedThisTick { starvedTickCount += 1 }
        uploadBlockedOnFullPool = starvedThisTick

        if pendingCursor == pendingAdds.count {
            pendingAdds.removeAll(keepingCapacity: true)
            pendingCursor = 0
        } else if pendingCursor > 64, pendingCursor * 2 > pendingAdds.count {
            pendingAdds.removeFirst(pendingCursor)
            pendingCursor = 0
        }

        if dirty { cloud.commitBatchUpdates() }

        residentChunks = slotsByChunk.count
        residentPoints = cloud.residentPointCount
    }

    /// Ticks' worth of upload budget the backlog may hold before ``pump()``
    /// stops polling the source.
    private static let backlogTicks = 4

    /// Whether the upload backlog is short enough to take another delta.
    ///
    /// Only first uploads count. Chunks queued by ``invalidateResidentChunks()``
    /// are already resident, and re-processing a whole cloud takes many ticks;
    /// evictions must keep arriving meanwhile so a chunk the source has dropped
    /// is not re-processed first.
    private var backlogHasRoom: Bool {
        let chunkLimit = maxChunkUploadsPerTick.multipliedReportingOverflow(by: Self.backlogTicks)
        let byteLimit = maxUploadBytesPerTick.multipliedReportingOverflow(by: Self.backlogTicks)
        if chunkLimit.overflow, byteLimit.overflow { return true }
        var chunks = 0
        var bytes = 0
        for chunk in pendingAdds[pendingCursor...] where !invalidatedChunks.contains(chunk.id) {
            chunks += 1
            bytes += chunk.xyzLow.count + chunk.xyzMed.count + chunk.xyzHigh.count
                + chunk.colors.count + chunk.levels.count
            if !chunkLimit.overflow, chunks >= chunkLimit.partialValue { return false }
            if !byteLimit.overflow, bytes >= byteLimit.partialValue { return false }
        }
        return true
    }

    /// Record a notice for this tick, collapsing an exact repeat (several
    /// oversized chunks of the same shape in one drain would otherwise each
    /// append an identical entry).
    private func raise(_ notice: StreamingNotice) {
        if !notices.contains(notice) { notices.append(notice) }
    }

    /// Closes the underlying source. Idempotent on the source side.
    ///
    /// Drops the upload backlog, so the "blocked on a full slot pool" verdict
    /// (and its notices) goes with it — a closed adapter has nothing left to
    /// place, and must not keep reporting `.settled(.clamped(byPool: true))`.
    /// ``hasEverDroppedOversizedChunk`` deliberately survives: it records a pool
    /// that was sized too small, which closing does not undo.
    public func close() {
        pendingAdds.removeAll()
        pendingCursor = 0
        uploadBlockedOnFullPool = false
        notices.removeAll()
        // The retained payloads exist only to feed ``invalidateResidentChunks()``,
        // which a closed adapter will never service — releasing them here is the
        // difference between a closed adapter costing nothing and costing the
        // whole resident set in host memory. `slotsByChunk` deliberately survives:
        // closing the source does not empty the pool, and ``onChunkEvicted`` is
        // documented not to fire on close.
        retainedChunks.removeAll()
        invalidatedChunks.removeAll()
        source.close()
    }
}

// MARK: - Slot-pool sizing

public extension StreamingAdapter {
    /// Hard ceiling on a streaming pool's slot count, **across all clouds**.
    ///
    /// Every slot costs one threadgroup per frame in the LODSelect dispatch
    /// whether or not it is resident, so the ceiling is a frame-time bound, not
    /// a memory one. ``slotCapacity(for:budgetBytes:sharingWith:)`` divides it by
    /// the number of concurrently streaming clouds, so N clouds cost what one
    /// did.
    static let maxSlotCapacity = 65536

    /// Slot-count headroom over the byte budget, absorbing slot granularity.
    ///
    /// The driver clamps its wanted set by *bytes*, charging each node its actual
    /// point count; the pool allocates *whole slots*. Every small or partial leaf
    /// node still occupies a full slot, so a pool sized 1:1 against the budget
    /// runs out of slots long before the source stops admitting bytes — which
    /// shows up as ``StreamingNotice/slotPoolFull(capacity:)`` and a rising
    /// ``starvedTickCount``. Doubling absorbs the typical waste.
    static let slotGranularityHeadroom = 2

    /// Slot capacity for a streaming pool fed by `info` under `budgetBytes`.
    ///
    /// ```
    /// bytesPerSlot = info.pointsPerBatch × info.bytesPerPoint
    /// slots        = (budgetBytes / bytesPerSlot) × slotGranularityHeadroom
    /// capacity     = min(slots, maxSlotCapacity / concurrentClouds)
    /// ```
    ///
    /// clamped to at least 1. Exposed separately from ``makeCloud(context:source:budgetBytes:sharingWith:lodCapacity:label:)``
    /// for callers that build the cloud themselves (a custom `lodCapacity`,
    /// pre-seeded `files`) but want the same arithmetic.
    ///
    /// - Parameters:
    ///   - info: the opened source's metadata — supplies both `pointsPerBatch`
    ///     (the slot width the pool must match) and `bytesPerPoint`.
    ///   - budgetBytes: **this** source's byte budget, i.e. what you pass to
    ///     ``setBudget(bytes:)`` — already divided if you split a scene budget.
    ///   - concurrentClouds: how many streaming clouds share the frame, used to
    ///     divide ``maxSlotCapacity``.
    static func slotCapacity(
        for info: StreamingSourceInfo,
        budgetBytes: Int,
        sharingWith concurrentClouds: Int = 1
    ) -> Int {
        let bytesPerSlot = max(1, info.pointsPerBatch * info.bytesPerPoint)
        let slotsByBudget = max(1, budgetBytes / bytesPerSlot)
        let ceiling = max(1, maxSlotCapacity / max(1, concurrentClouds))
        return max(1, min(slotsByBudget * slotGranularityHeadroom, ceiling))
    }

    /// Build a slot-pool ``PointRasteriserPointCloud`` correctly sized for a
    /// streaming source — the pool this adapter expects, without hand-rolling
    /// the sizing arithmetic (or, worse, guessing `pointsPerBatch`).
    ///
    /// `pointsPerBatch` is taken from the source, so the pool's slot width
    /// matches the granularity the decoder emits; the slot count comes from
    /// ``slotCapacity(for:budgetBytes:sharingWith:)``.
    ///
    /// ```swift
    /// let source = try await CopcStreamingPointCloudSource.open(url, options: opts)
    /// source.setBudget(budgetBytes)
    /// let cloud = StreamingAdapter.makeCloud(
    ///     context: context, source: source.info, budgetBytes: budgetBytes
    /// )
    /// rasteriser.addPointCloud(cloud)
    /// let adapter = StreamingAdapter(source: source, cloud: cloud)
    /// ```
    ///
    /// - Parameter rasterisesDirectly: draw the cloud from the pool itself, with
    ///   no LOD set (the default). A streamed cloud draws nearly everything that
    ///   is resident, so the LOD set would only cost: a second set of buffers the
    ///   size of the pool, and a full re-select on every frame the camera moves.
    ///   Pass `false` for the LOD-set route, e.g. to amortise the select with
    ///   `PointRasteriserConfiguration.lodPointsPerFrame`. See
    ///   `PointRasteriserPointCloud.rasterisesDirectly`.
    /// - Parameter lodCapacity: for the LOD-set route only: forwarded to the
    ///   cloud; `nil` (the default) sizes each LOD set to the pool's full point
    ///   capacity so LOD overflow is impossible when every slot is resident.
    static func makeCloud(
        context: Context,
        source info: StreamingSourceInfo,
        budgetBytes: Int,
        sharingWith concurrentClouds: Int = 1,
        lodCapacity: Int? = nil,
        rasterisesDirectly: Bool = true,
        label: String = "PointRasteriserPointCloud.Streaming"
    ) -> PointRasteriserPointCloud {
        PointRasteriserPointCloud(
            context: context,
            slotCapacity: slotCapacity(for: info, budgetBytes: budgetBytes, sharingWith: concurrentClouds),
            pointsPerBatch: info.pointsPerBatch,
            lodCapacity: lodCapacity,
            rasterisesDirectly: rasterisesDirectly,
            label: label
        )
    }
}
