# API

This document covers the package's public surface, across both products:

- **`SatinPointRasteriser`** — the renderer. Depends only on Satin; no C++ interop.
- **`SatinPointRasteriserStreaming`** — the COPC/SwiftPDAL out-of-core adapter
  (`StreamingAdapter`). Built with `.interoperabilityMode(.Cxx)`, so consumers that only
  import `SatinPointRasteriser` pay no C++-interop cost. See
  [Streaming (COPC / out-of-core)](#streaming-copc--out-of-core).

## Main Types

### `PointRasteriser`

`PointRasteriser` is a Satin `Object` that owns the LOD-compaction + rasterization compute
pipeline and the composited output texture.

```swift
let rasteriser = PointRasteriser(context: context)
scene.add(rasteriser)
```

Use it inside a Satin renderer, same two-call shape as the sibling:

```swift
try renderer.draw(
    frame: frameTime,
    renderPassDescriptor: renderPassDescriptor,
    commandBuffer: commandBuffer,
    scene: scene,
    camera: camera
)

try rasteriser.draw(
    renderPassDescriptor: renderPassDescriptor,
    commandBuffer: commandBuffer
)
```

Both throw, as Satin's draws do (`SubmissionError`, GPU allocation failures). The
composite loads the pass's colour and depth whatever the descriptor's load actions say,
and falls back to the always-on-top overlay when the pass has no depth attachment.

Outside a Satin scene (offscreen renders, benchmarks, tests), drive it yourself each frame:

```swift
rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
try rasteriser.encode(commandBuffer)
```

There is also a viewport-scoped composite for stereo / sub-rect offline rendering, which
forwards to Satin's `PostProcessEncoder.draw(viewports:)` (same depth-aware vs.
always-on-top branching):

```swift
try rasteriser.draw(
    renderPassDescriptor: renderPassDescriptor,
    commandBuffer: commandBuffer,
    viewport: MTLViewport(originX: 0, originY: 0, width: 512, height: 512, znear: 0, zfar: 1)
)
```

Call `resize` from your view renderer's resize path:

```swift
rasteriser.resize(size: size, scaleFactor: scaleFactor)
```

Key properties:

```swift
public var configuration: PointRasteriserConfiguration
public var renderScale: Float                         // supersampling factor, default 1, clamped to >= 1
public private(set) var outputTexture: MTLTexture?    // .rgba8Unorm, composited result
public private(set) var depthTexture: MTLTexture?     // .r32Float, reverse-Z NDC depth
public let capabilities: RasteriserCapabilities
```

Point cloud management:

```swift
@discardableResult
public func addPointCloud(_ cloud: PointRasteriserPointCloud) -> PointRasteriserPointCloud

public func removePointCloud(_ cloud: PointRasteriserPointCloud)

public var pointClouds: [PointRasteriserPointCloud]       // whole subtree
public var visiblePointClouds: [PointRasteriserPointCloud] // honors Object.visible up the chain
```

Each phase (LODSelect, depth, color) runs across all visible clouds before the next phase
starts, so occlusion between clouds is independent of add order.

Init takes an optional override for the 64-bit nearest-mode fast path (normally probed from
the device):

```swift
public init(context: Context, label: String = "PointRasteriser", use64BitAtomics: Bool? = nil)
```

#### Assigning `configuration` is cheap when nothing changed

`PointRasteriserConfiguration` is `Equatable`, and the rasteriser's `configuration` `didSet`
early-outs when the new value equals the old one. Rebuilding and re-assigning the whole
struct every frame — the natural shape when the config is driven from UI state — costs one
struct comparison in the steady state, not a full uniform re-push. Prefer that to hand-rolled
change tracking:

```swift
// Per frame — a no-op unless something actually changed.
rasteriser.configuration = makeConfiguration(from: appState)
```

Only a *different* value re-pushes uniforms into the pass processors. Changing `enableCLOD`,
`lodBias`, or `enableLODDither` additionally calls `restartLODSweep()` for you, since those
changes invalidate whatever sweep is in flight.

#### `renderScale` (supersampling)

The depth/color/resolve/hole-fill passes render at `viewport × renderScale` and the composite
resolves back down to the drawable, trading roughly `renderScale²` fill cost and memory for
anti-aliased point edges. `1` (the default) is a no-op. The composite's single bilinear tap
resolves a 2× footprint exactly, so `2` is the quality sweet spot; higher factors keep costing
`renderScale²` with diminishing resolve quality. Values below `1` are clamped up.

For anti-aliasing alone, `configuration.pointEdgeAntialiasing` is far cheaper — see
[Point size](#point-size).

#### LODSelect skip telemetry

```swift
public private(set) var lodSelectSkippedLastFrame: Int
public private(set) var lodSelectRanLastFrame: Int
```

In full-sweep mode (`lodPointsPerFrame == 0`) the rasteriser caches a per-(cloud, camera)
selection key — view/projection/world matrices, screen size, `enableFrustumCulling`,
`lodBias`, `enableCLOD`, `enableLODDither`, and the cloud's `contentGeneration` — and reuses
the existing front set when nothing selection-affecting changed. These two counters report
how many visible clouds were skipped vs. actually re-selected on the last `encode`, which is
the cheapest way to confirm a static camera really is paying nothing for LODSelect.

#### Per-pass GPU timing

```swift
public var isPassTimingEnabled: Bool                       // default false
public var lastPassTimings: [PassTimings]                  // most recent COMPLETED frame
public var onPassTimings: (([PassTimings]) -> Void)?       // fires as each frame completes

public struct PassTimings: Sendable, Equatable {
    public let label: String            // "Depth", "Color", "LODSelect", …
    public let gpuMilliseconds: Double  // GPU time between the encoder's stage boundaries
}
```

GPU time per internal encoder, sampled with `MTLCounterSampleBuffer` attachments at each
encoder's stage boundaries. Use it to find which pass a frame is actually spending its time
in before optimising anything.

```swift
rasteriser.isPassTimingEnabled = true
// …a frame or two later…
for pass in rasteriser.lastPassTimings {
    print(String(format: "%@ %.3f ms", pass.label, pass.gpuMilliseconds))
}
```

- **Off by default, and free while off** — one `Bool` test per encoder. No descriptors, no
  allocation, and dispatch types / encoder ordering are unchanged, so switching timing on
  cannot change what is rendered.
- **One frame of latency.** Timestamps resolve in the command buffer's completion handler, so
  `lastPassTimings` describes the most recently *completed* frame, not the one you are
  encoding. It is empty until the first timed command buffer completes. `onPassTimings` fires
  on Metal's completion thread — hop to your own actor before touching UI.
- **Sums can exceed the whole-command-buffer time.** Most passes are encoded with
  `MTLDispatchType.concurrent`, so on Apple9-class hardware neighbouring encoders overlap on
  the GPU. Treat each entry as that encoder's own busy time and compare entries against each
  other or against themselves across a change; do not read Σ passes as the frame cost
  (`cb.gpuEndTime - cb.gpuStartTime` is the frame cost).
- **Unsupported devices stay off.** Setting `true` where
  `MTLCounterSamplingPoint.atStageBoundary` is unavailable leaves the flag `false` and records
  a `.warning` in [`diagnostics`](#diagnostics).
- Labels are the encoder's, minus the rasteriser's own `label.` prefix. High-quality-average
  mode reports `LODReset`, `LODSelect`, `LODFinalize`, `Clear`, `Depth`, `Color`, `Resolve`,
  and `HoleFill`; nearest-point mode reports `NearestReset` plus either `NearestWinner64` or
  `NearestDepth` + `NearestIndex`, then `NearestSplit` and `NearestResolve`. A pass that
  batches several clouds into one encoder reports **one** entry; a pass that runs several
  encoders (hole-fill iterations) reports one entry per encoder, all sharing the same label.

`PointRasteriserBench` exposes the same data: `PR_BENCH_PASS_TIMINGS=1` prints a median
per-pass breakdown table under each cell's variant table.

#### Diagnostics

```swift
public private(set) var diagnostics: [PointRasteriserDiagnostic]
public var onDiagnostic: ((PointRasteriserDiagnostic) -> Void)?

public struct PointRasteriserDiagnostic: Sendable, Hashable, CustomStringConvertible {
    public enum Severity: Sendable, Hashable { case warning, error }
    public let severity: Severity
    public let pass: String     // "DepthPass", "LODSelect", "Configuration", a cloud's label, …
    public let message: String
    public var description: String { "[\(pass)] \(message)" }
}
```

Non-fatal setup/usage problems the rasteriser detected. The rasteriser renders what it can;
diagnostics tell you what silently isn't working — a kernel-name mismatch, a shader that
failed to compile, a uniform name (or type) that doesn't match the kernel's, `encode`
called before the first `update`, or a configuration combination where one field cancels
another (`PointRasteriserConfiguration.validate()`, tagged `"Configuration"`, run on every
config change). All of those otherwise present as a black screen or a dead knob with no
other signal.

**`diagnostics.isEmpty` after the first `encode(in:)` / `encode(_:)` means everything compiled and every
uniform found its parameter.** Entries are oldest first, deduplicated (a given
`(severity, pass, message)` is recorded once per rasteriser lifetime), and capped at 64.
`onDiagnostic` fires once per unique diagnostic, on the thread that detected it — typically
the render thread inside `update`/`encode` — so hop to your own actor before touching UI.

```swift
rasteriser.onDiagnostic = { print("point rasteriser:", $0) }
// …first frame…
if !rasteriser.diagnostics.isEmpty { rasteriser.diagnostics.forEach { print($0) } }
```

A pass with no compiled pipeline names the kernel Satin actually looked for, which is where
the classic acronym trap shows up: the kernel name is derived from the processor's class name
and a leading run of capitals is lowercased whole, so `LODSelect` looks for `lodselectUpdate`,
not `lodSelectUpdate`. The LOD-capacity overflow warning (also `os_log`ged) arrives here as a
`.warning` tagged with the cloud's label.

Sketch-owned passes report here too: a `DisplacementPass`/`TintPass` whose kernel fails to
build reports once as `"DisplacementPass"`/`"TintPass"` and exposes the same failure locally as
`isReady`/`lastError` — see [Pass build state](#pass-build-state-isready--lasterror).

### `PointRasteriserPointCloud`

`PointRasteriserPointCloud` is a Satin `Object` that owns the GPU buffers for one packed
point cloud: the quantized source layout plus the compacted "LOD point cloud" the LODSelect
pass fills every frame (or every amortized sweep).

```swift
let packed = PointCloudFixtures.cubeGrid(pointsPerAxis: 64)
let cloud = PointRasteriserPointCloud(context: context, packed: packed)
rasteriser.addPointCloud(cloud)
```

Because it's an `Object`, the cloud can be transformed through Satin object transforms:

```swift
cloud.position = [0, 0, -2]
cloud.scale = [2, 2, 2]
```

There are three initializers, one per content strategy:

```swift
// 1. Wholesale, CPU-packed.
public init(
    context: Context,
    packed: PackedPointCloud,
    lodCapacity: Int? = nil,
    label: String = "PointRasteriserPointCloud"
)

// 2. Wholesale, empty buffers sized for a GPUPacker to fill in place.
public init(
    context: Context,
    gpuPackPointCount count: Int,
    pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
    lodCapacity: Int? = nil,
    label: String = "PointRasteriserPointCloud"
)

// 3. Mutable slot pool, for streaming.
public init(
    context: Context,
    slotCapacity: Int,
    pointsPerBatch: Int,
    files: [RasterFile]? = nil,
    lodCapacity: Int? = nil,
    label: String = "PointRasteriserPointCloud"
)
```

**LOD capacity is per-cloud, and `nil` is the right answer.** `lodCapacity` caps each
compacted LOD buffer set. It defaults to the cloud's full point capacity — the source point
count for a wholesale cloud, `slotCapacity × pointsPerBatch` for a pool — so **overflow is
impossible by default**. Pass a smaller value only as a deliberate memory saver; survivors
beyond it are dropped, scattering batch-shaped holes across the image (and the cloud
`os_log`s a one-shot warning). Memory math: a LOD set is 20 B per point (SoA: 12 B position +
4 B color + 4 B index), doubled once amortization double-buffers — 44M points ≈ 880 MB, or
≈ 1.76 GB amortized. `lodCapacity` also grows automatically on an in-place replace, so a
replace can never silently reintroduce truncation.

> There is **no** `lodCapacity` on `PointRasteriserConfiguration`. It was removed; set it on
> the cloud.

Shape / residency properties:

```swift
public private(set) var totalPoints: Int          // source capacity (pool: slotCapacity × pointsPerBatch)
public private(set) var batchCount: Int           // batch slots LODSelect dispatches over
public private(set) var lodCapacity: Int
public private(set) var pointsPerBatch: Int
public let isSlotPool: Bool
public private(set) var residentBatchCount: Int
public private(set) var residentPointCount: Int
public var freeSlotCount: Int
public private(set) var sourceBoundsMin: SIMD3<Float>   // object-space AABB, handy for framing
public private(set) var sourceBoundsMax: SIMD3<Float>
public private(set) var contentGeneration: UInt64       // bumps on every GPU-visible content change
```

CPU-readable LOD sweep telemetry (no GPU stall — backed by `.storageModeShared` buffers):

```swift
public var lodCount: Int            // front sweep's published survivor count (clamped to lodCapacity)
public var lodOverflow: Int         // points dropped for want of LOD capacity
public var lodOverflowed: Bool
public var lodSweepProgress: Float  // see below
public var isDoubleBuffered: Bool   // true once amortization has allocated the 2nd LOD set
```

`lodSweepProgress` has three states, because the cursor alone is ambiguous (it resets to 0 on
completion):

- `0` — no front data yet; the first sweep has never completed.
- `(0, 1)` — a back sweep is in flight, that fraction of the batches through.
- `1` — idle or complete: there is front data and no partial sweep outstanding.

Picking support:

```swift
public func frontLODSourceIndex(at lodIndex: Int) -> UInt32?
```

#### Replacing a cloud's contents in place

Two overloads replace a **wholesale** cloud's entire contents without changing object
identity, so scene nodes, selections and picking bindings survive the swap. This is the
migration path from constructing a new cloud and calling `removePointCloud`/`addPointCloud`:

```swift
// CPU-packed replace.
public func replacePackedPointCloud(_ packed: PackedPointCloud)

// GPU replace: packs caller-owned shared buffers straight into this cloud's
// source buffers on a fresh command buffer, committed and waited on before returning.
public func replacePackedPointCloud(
    packer: GPUPacker,
    queue: MTLCommandQueue,
    positions: MTLBuffer,
    colors: MTLBuffer,
    count: Int,
    shuffle: Bool = true
)
```

Both are decode-identical for the same input, and both:

- grow the source and LOD buffers to fit but **never shrink** them, so a smaller replace
  reuses the existing allocation and only the first `batchCount` slots render;
- bump `contentGeneration`, invalidating the rasteriser's full-sweep LODSelect-skip cache;
- grow `lodCapacity` to the new source point count;
- reset the amortized sweep to a fresh **full** sweep, so the front set is never a partial or
  mixed (old + new) sweep;
- drop `displacementBuffer` / `tintBuffer` / `prevDisplacementBuffers` **if the point count
  changed** — the Displacement/Tint passes re-allocate them zeroed on the next encode.

Both `precondition(!isSlotPool)`: slot pools mutate through `addBatches`/`removeBatches`
instead. A common pairing is to mint a reusable GPU-pack cloud once
(`PointRasteriserPointCloud(context:gpuPackPointCount:…)`) and call the GPU overload on every
reload.

#### Slot pools (mutable residency)

A slot-pool cloud is `slotCapacity` fixed-width batch slots that a streaming source (or your
own code) pages in and out. Every slot's `firstPoint` is pinned to `slot × pointsPerBatch` so
the batch table stays sorted ascending regardless of residency — the sketch-kernel binary
search depends on that ordering.

```swift
@discardableResult
public func addBatches(
    positionsXYZLow: Data,
    positionsXYZMed: Data,
    positionsXYZHigh: Data,
    colors: Data,
    levels: Data,
    batches: [RasterBatch],
    commit: Bool = true
) throws(SlotPoolError) -> [Int]                  // -> chosen slot index per input batch

public func removeBatches(slots: [Int], commit: Bool = true)
public func clearAllBatches()
public func commitBatchUpdates()

@discardableResult
public func reserveContiguousSlots(_ count: Int) -> Int?
```

`addBatches` **throws** on the three failures that depend on the *inputs* rather than on the
calling code:

```swift
public enum SlotPoolError: Error, Equatable, Sendable {
    case insufficientFreeSlots(needed: Int, free: Int)
    case batchExceedsSlotCapacity(numPoints: Int, pointsPerBatch: Int)
    case sourceDataTooSmall(blob: PointBlob, needPoints: Int, havePoints: Int)  // .xyzLow … .levels

    public enum PointBlob: String, Sendable { case xyzLow, xyzMed, xyzHigh, colors, levels }
}
```

All three are validated **before** a single slot is consumed or a single byte copied, so a
throw leaves the pool exactly as it was — check `freeSlotCount`, free slots or re-pack, and
retry. The remaining checks stay `precondition`s because they indicate broken calling code,
not bad data: calling a slot-pool method on a wholesale cloud, or handing `removeBatches` a
slot index it never issued. `removeBatches` / `clearAllBatches` therefore do **not** throw.

Each input `batches[i]` describes a contiguous run starting at `batches[i].firstPoint` in the
supplied blobs; the run is copied into a free slot and its `firstPoint`/`state` are rewritten.
Pass `commit: false` for a burst of add/remove calls and publish once with
`commitBatchUpdates()` — that's one `batchesBuffer` upload instead of N.
`reserveContiguousSlots(_:)` claims a contiguous run of free slots (for a GPU write that
needs one destination range) and returns the first slot index, or `nil` if no such run
exists. All four `precondition(isSlotPool)`.

Mutations are safe against an in-flight amortized sweep: they only touch the source and
**back** buffers, and LODSelect gates on each batch's `state`. The one accepted staleness is
that a batch removed *behind* the sweep cursor leaves its already-appended points in the back
set until the next full sweep re-selects without it.

### Per-point displacement (animated noise, deformers, jitter)

`PointRasteriserPointCloud.displacementBuffer` is an optional `MTLBuffer` of `float3` deltas
(stride 16, one entry per pack-order point index). While `PointRasteriser.isDisplacementActive`
(i.e. some `DisplacementPass` holds the rasteriser's displacement slot), the depth and color passes add
`displacements[pointIndex]` to each decoded position before projection — both passes see the
same delta, so depth and color land on the same pixel. `.highQualityAverage` mode only;
`.nearestPoint` ignores displacement (mirrors the sibling — picking also uses undisplaced
positions).

The easiest way to drive it is a `DisplacementPass`:

```swift
let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, live: true)
pass.bindUserBuffers = { encoder in
    var t = time
    encoder.setBytes(&t, length: MemoryLayout<Float>.stride, index: DisplacementPass.bufferUser0)
}
// Every frame, before rasteriser.encode(...):
pass.encode(commandBuffer: commandBuffer)   // all clouds, or pass `cloud:` for one
```

```swift
public init(
    rasteriser: PointRasteriser,
    kernelURL: URL,
    kernelName: String = "computeDisplacement",
    live: Bool = true
)
public func encode(commandBuffer: MTLCommandBuffer, cloud: PointRasteriserPointCloud? = nil)
public func disable()
public var bindUserBuffers: ((MTLComputeCommandEncoder) -> Void)?
public var onReloaded: (() -> Void)?

// Build state (same shape on TintPass)
public var isReady: Bool                            // pipeline built and last build succeeded
public var lastError: PassError?                    // typealias for PointRasteriserPassError
```

`DisplacementPass` owns the pipeline build (with `MetalFileCompiler` live reload when
`live: true`), auto-allocates `displacementBuffer` on first encode, and **claims the
rasteriser's displacement slot** for itself. With `cloud: nil` it dispatches for **every**
cloud on the rasteriser, each with its own auto-allocated buffer. Call `pass.disable()` to
release the slot without tearing the pass down.

##### Activation is per pass, not global

`encode` claims the slot for *that* pass; `disable()` releases it **only if that pass still
holds it**. So:

- Two passes can coexist: whichever encoded most recently drives the effect.
- Calling `disable()` every frame on passes that aren't encoding is **harmless** — it can no
  longer switch off another pass's effect, so the disable-the-loser-first ordering dance (and
  the `defer`-based workarounds it forced) is unnecessary.
- The slot **persists across frames** until released or claimed by another pass, so
  "encode once, keep drawing" still works.

Read the resulting state with `PointRasteriser.isDisplacementActive` / `.isTintActive` /
`.isTintAlphaCoverage` / `.tintOcclusionThreshold`.

> **Breaking (0.2.0):** this replaces the rasteriser-global
> `configuration.applyDisplacement` / `applyTint` / `tintAlphaIsCoverage` flags, which any
> pass could stomp. Those three fields are gone; read the `is*Active` properties instead.

#### Pass build state (`isReady` / `lastError`)

A kernel that never compiled looks exactly like "effect off": the pass no-ops every
`encode`. `isReady` / `lastError` are the signal.

```swift
public enum PointRasteriserPassError: LocalizedError {   // DisplacementPass.PassError, TintPass.PassError
    case sourceUnavailable(url: URL, underlying: Error)      // kernel file (or an #include) unreadable
    case compilationFailed(underlying: Error)                // MSL didn't compile
    case kernelNotFound(name: String, file: String)          // no `kernel void <name>` in the file
    case pipelineCreationFailed(name: String, underlying: Error)
}
```

**`isReady == false` after construction means the kernel never compiled — check `lastError`.**
Every failure is also reported once through [Diagnostics](#diagnostics) as an `.error` tagged
`"DisplacementPass"` / `"TintPass"`, with the kernel file + function name in the message (hosts
usually run several passes, so the tag alone doesn't identify the instance). The old `print()`s
are gone — a host never sees stdout.

Reports happen at *build* time, i.e. inside `init` and inside each live reload, so set
`rasteriser.onDiagnostic` **before** constructing passes if you want the callback; the
`rasteriser.diagnostics` array records it either way.

Live reload: a failed rebuild **keeps the last good pipeline** (the previously compiled kernel
keeps running rather than the effect vanishing mid-session) and sets `lastError`; a later
successful rebuild clears it and `isReady` returns to `true`. Diagnostics dedup on the exact
message, so a second, *different* failure still comes through, while re-saving the same broken
edit doesn't append a new entry — `lastError` is always current regardless.

```swift
let pass = DisplacementPass(rasteriser: rasteriser, kernelURL: url, live: true)
pass.onReloaded = { if !pass.isReady { print("displacement reload failed:", pass.lastError!) } }
```

**Sketch contract** (byte-identical to Satin-ComputeRasteriser's `DisplacementPass` — sketches
written against the sibling compile unchanged here). The package's `ScrSketchPreamble` is
concatenated before your kernel source and exposes:

```metal
typedef struct {
    int  state;
    float minX, minY, minZ;
    float maxX, maxY, maxZ;
    uint numPoints;
    uint firstPoint;
    uint fileIndex;
    uint lodCum01, lodCum23, lodCum45, lodCum67;   // cumulative LOD level counts
    uint padding7, padding8;
} RasterBatch;

float3 scr_decodePointAt(uint pointIndex, RasterBatch batch,
    device const uint *xyzLow, device const uint *xyzMed, device const uint *xyzHigh,
    device const uchar *levels);

float4 scr_decodeColorAt(uint pointIndex, device const uint *colors);

bool scr_resolveDisplacementThread(uint id, constant ScrDisplacementInfo &info,
    device const RasterBatch *batches,
    thread RasterBatch &batch, thread uint &pointIndex, thread uint &localOffset);
```

Buffer slot constants (mirrors `SCR_DISP_BUF_*`, auto-bound by the
`SCR_DISPLACEMENT_KERNEL_BUFFERS` macro):

```swift
public static let bufferBatches: Int = 0
public static let bufferXYZLow: Int = 1
public static let bufferXYZMed: Int = 2
public static let bufferXYZHigh: Int = 3
public static let bufferLevels: Int = 4
public static let bufferDisplacements: Int = 5
public static let bufferInfo: Int = 6
public static let bufferColors: Int = 7
public static let bufferUser0: Int = 8   // ... bufferUser7 = 15
```

Minimal kernel:

```metal
kernel void computeDisplacement(
    uint id [[thread_position_in_grid]],
    SCR_DISPLACEMENT_KERNEL_BUFFERS,
    constant float &time [[buffer(SCR_DISP_BUF_USER0)]]
) {
    RasterBatch batch; uint pointIndex; uint localOffset;
    if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
    const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
    displacements[pointIndex] = float3(0.0, sin(p.x * 8.0 + time * 3.0) * 0.08, 0.0);
}
```

Notes:

- **Deltas, not absolute positions.** `displacements[i]` is added after decode.
- Write a **NaN** displacement to cull a point — both depth and color passes skip a point
  whose displaced position is NaN (a true removal, not just invisible).
- **Pack-order indexing.** `pointIndex` is the same index `frontLODSourceIndex(at:)` returns
  and `PackedPointCloud.orderedPositions`/`sourceIndices` use.
- Internal difference from the sibling (contract preserved): this package packs a cloud's
  points **contiguously**, so `scr_resolveDisplacementThread` binary-searches the batch table
  by `firstPoint` rather than dividing by a fixed slot stride. User kernels are unaffected.
  Slot pools keep their batch table sorted by `firstPoint` for exactly this reason.
- **Frustum culling sees undisplaced bounds.** Large displacements can push points outside
  their batch's AABB; disable `enableFrustumCulling` or keep displacement within roughly one
  batch radius.

### Per-point tint (color replace / translucent defocus)

`PointRasteriserPointCloud.tintBuffer` is an optional `MTLBuffer` of `float4` (pack-order
index). While `PointRasteriser.isTintActive` (i.e. some `TintPass` holds the rasteriser's tint
slot), the color pass composes
`final = mix(stored.rgb, tint.rgb, tint.a)`:

- `tint.a == 0` — pass-through (no visual change).
- `tint.a == 1` — full color replacement.
- `tint.a < 0` — discard sentinel; the point contributes nothing (a pixel covered only by
  such points ends up transparent).

Driven the same way as displacement, via `TintPass` (same initializer shape, with
`kernelName: String = "computeTint"`):

```swift
let tint = TintPass(rasteriser: rasteriser, kernelURL: url, live: true)
tint.encode(commandBuffer: commandBuffer)   // claims the rasteriser's tint slot
```

Set `tint.alphaIsCoverage = true` to opt into **translucent defocus** (weighted-blended
OIT): the kernel writes a circle-of-confusion into `tints[i].a`, and the rasteriser then
treats those points as translucent (accumulate coverage-weighted `a = 1 − tint.a`) instead
of a color mix. The mode travels with the slot claim, so the rasteriser always uses the
**active** tint pass's `alphaIsCoverage` (readable as `PointRasteriser.isTintAlphaCoverage`) —
see the [Depth of field recipe](#depth-of-field-recipe) below, which combines this with
`DisplacementPass`.

The accumulation stays **occlusion-aware**, gated by `tint.occlusionThreshold` (default
`0.5`, also carried with the slot claim and readable as
`PointRasteriser.tintOcclusionThreshold`). A point writes the nearest-surface depth buffer
only while `tints[i].a < occlusionThreshold`; the color pass then depth-tests its OIT
accumulation against that buffer, leniently — a pixel with *no* settled depth (covered only
by non-occluding points) still accumulates. So in-focus and mildly defocused points occlude
what is behind them, while heavily defocused points neither occlude nor get culled in front
of sharp geometry. At `tint.a == 0` everywhere the accumulation collapses to the front
surface, i.e. visually the same as coverage mode off. Lower the threshold to let blur bleed
through more geometry, raise it toward `1` to keep even very defocused points solid.
(Pure motion-blur accumulation, which also routes through OIT, is unaffected: it stays
depth-test-free unless coverage mode is on too.)

`TintPass` carries the same `isReady` / `lastError` build state as `DisplacementPass` (see
[Pass build state](#pass-build-state-isready--lasterror)), reporting failures to the
diagnostics channel tagged `"TintPass"`, and the same per-pass slot semantics (`disable()`
releases the tint slot only if this pass holds it).

Buffer slots mirror `DisplacementPass` (`SCR_TINT_BUF_*`; `bufferBatches`…`bufferColors` at
0–7 with `bufferTints` at 5, and `bufferUser0`…`bufferUser7` at 8–15); the output buffer is
`device float4 *tints`. `.highQualityAverage` mode only; nearest-point mode ignores tint.

### Depth of field recipe

Both packages ship the same DoF recipe on top of `DisplacementPass` + `TintPass`: a
`DisplacementPass` scatters out-of-focus points along a per-point random direction
(`dofHash3`), scaled by a circle-of-confusion computed from view-space depth vs. a focal
distance; a `TintPass` (with `alphaIsCoverage = true`) writes that same circle-of-confusion
into `tint.a` so out-of-focus points become translucent instead of hard-occluding. Both
kernels share a small `CameraUniforms`/`DofParams` byte-compatible pair bound at
`bufferUser0`/`bufferUser1`:

```metal
typedef struct {
    float4x4 modelView;     // camera.view · cloud.world
    float    near;
    float    far;
    float    focalDistance; // sharp distance from the camera, view-space units
} CameraUniforms;
typedef struct {
    float band;       // sharp half-band, fraction of focalDistance
    float falloff;    // ramp to full effect, fraction of focalDistance
    float scatter;    // jitter spread, fraction of focalDistance
    float maxDefocus;  // transparency cap (1 = a point can fully vanish)
} DofParams;
```

`band`/`falloff`/`scatter` are fractions of `focalDistance`, so the effect auto-scales to
whatever cloud is loaded. See `Sources/PointRasteriserExample/PointRasteriserExampleRenderer.swift`
(`makeDofPasses`/`encodeDof`/`bindDof` + the embedded kernel strings) for the full,
directly-portable implementation — it is a verbatim adaptation of
`Satin-ComputeRasteriser`'s `ComputeRasteriserAppRenderer` DoF extension, since the sketch
contract is unchanged between the two packages.

### Picking

```swift
public func pickPointIndex(
    atNDC ndc: SIMD2<Float>,
    in cloud: PointRasteriserPointCloud,
    camera: Camera,
    searchRadius: Int = 10
) throws -> UInt32?
```

Runs the nearest-winner pass for `cloud` off-screen on its own command buffer, **waits for
GPU completion**, reads back the winning LOD index in a small band around the cursor (point
clouds are sparse, so the exact pixel is often empty), and maps it through the cloud's front
LOD source indices to a **pack-order source index** — the same index
`DisplacementPass`/`TintPass` buffers use, and into
`PackedPointCloud.orderedPositions`/`sourceIndices`. `ndc` is `[-1, 1]` with **y up**;
`renderScale` is handled internally (the pick runs in the supersampled space, NDC is
resolution-independent).

Because it blocks on the GPU, call it **between frames** (e.g. a click handler), never inside
the render loop.

### `PackedPointCloud`

CPU-side packed point data, produced by `PointCloudPacker.pack(...)` or
`PLYPointCloudLoader`:

```swift
public struct PackedPointCloud: Sendable {
    public var batches: [RasterBatch]
    public var files: [RasterFile]
    public var xyzLow: [UInt32]
    public var xyzMed: [UInt32]
    public var xyzHigh: [UInt32]
    public var colors: [UInt32]
    public var levels: [UInt8]
    public var boundsMin: SIMD3<Float>
    public var boundsMax: SIMD3<Float>
    public var orderedPositions: [SIMD3<Float>]  // pack-order; empty if a loader didn't preserve it
    public var sourceIndices: [UInt32]            // pack-order → original input index
    public var pointCount: Int { colors.count }
    public var batchCount: Int { batches.count }
}
```

Coordinates are quantized per batch into three 10-bit chunks (`xyzLow`/`xyzMed`/`xyzHigh` —
30-bit combined at LOD level 0, 20-bit at level 1, 10-bit at level 2+, matching each point's
`levels` entry). Colors pack as `R | (G << 8) | (B << 16) | (A << 24)`.

### `PointRasteriserConfiguration`

Stored properties, in declaration order:

```swift
public struct PointRasteriserConfiguration: Sendable, Equatable {
    public var renderMode: RenderMode                    // .highQualityAverage | .nearestPoint
    public var enableSimdAggregation: Bool                // simdgroup pre-reduce before atomics
    public var pointSizing: PointSizing                   // .screenSpace(pixels:) | .worldSpace(radius:minimumPixels:maximumPixels:)
    public var enableFrustumCulling: Bool
    public var enableCLOD: Bool
    public var lodBias: Int
    public var enableLODDither: Bool
    public var lodPointsPerFrame: Int                     // 0 = full sweep; see Amortization below
    public var backgroundColor: SIMD4<Float>
    public var depthTolerance: Float
    public var enablePointRejection: Bool                 // VAST 2011 cone occlusion, merged into resolve
    public var rejectionConeThreshold: Float              // radians
    public var holeFillIterations: Int
    public var colorizeChunks: Bool
    public var colorizeOverdraw: Bool
    public var writesSceneDepth: Bool
    public var motionBlur: Float
    public var motionBlurSamples: Int
    public var motionBlurMaxSpread: Float
    public var pointEdgeAntialiasing: Bool

    /// Representable-but-inert combinations, as warnings. The rasteriser runs
    /// this on every configuration change and routes the result through its
    /// diagnostics channel (deduplicated).
    public func validate() -> [PointRasteriserDiagnostic]
}
```

Defaults, exactly as declared on `init`:

| Parameter | Default | Parameter | Default |
|---|---|---|---|
| `renderMode` | `.highQualityAverage` | `writesSceneDepth` | `true` |
| `depthTolerance` | `0.01` | `motionBlur` | `0.0` |
| `backgroundColor` | `SIMD4<Float>(0, 0, 0, 0)` | `motionBlurSamples` | `8` |
| `enableFrustumCulling` | `true` | `motionBlurMaxSpread` | `64.0` |
| `lodBias` | `0` | `enableSimdAggregation` | `false` |
| `enableCLOD` | `true` | `lodPointsPerFrame` | `0` |
| `enableLODDither` | `true` | `enablePointRejection` | `false` |
| `holeFillIterations` | `0` | `rejectionConeThreshold` | `0.5` |
| `colorizeChunks` | `false` | `pointEdgeAntialiasing` | `false` |
| `colorizeOverdraw` | `false` | `pointSizing` | `.screenSpace(pixels: 5)` |

> **Initializer parameter order is deliberately *not* declaration order.** The shared fields
> come first in Satin-ComputeRasteriser's `ComputeRasteriserConfiguration.init` order, with
> the PointRasteriser-only additions (`enableSimdAggregation`, `lodPointsPerFrame`,
> `enablePointRejection`, `rejectionConeThreshold`, `pointEdgeAntialiasing`) appended at the
> end. Swift requires supplied arguments to follow declaration order even when everything is
> defaulted, so this is what lets sibling-style call sites compile unchanged. If a call fails
> to compile with "argument out of order", check the initializer, not the struct body.

> **Displacement / tint activation is not configuration.** As of 0.2.0 the
> `applyDisplacement` / `applyTint` / `tintAlphaIsCoverage` fields are **gone**. Effects are
> switched on by a `DisplacementPass`/`TintPass` claiming the rasteriser's slot on
> `.encode(commandBuffer:)` and off by `.disable()` (which only releases a slot the calling
> pass owns). Read `PointRasteriser.isDisplacementActive` / `.isTintActive` /
> `.isTintAlphaCoverage`; rebuilding `configuration` from scratch every frame can no longer
> disturb them. See [Per-point displacement](#per-point-displacement-animated-noise-deformers-jitter).

Modes:

- `.highQualityAverage` — LODSelect → depth → color → reject+resolve → hole fill. All
  visible clouds contribute. The only mode that honors displacement, tint, motion blur and
  edge antialiasing.
- `.nearestPoint` — single 64-bit packed-atomic winner pass on Apple9+ (`atomic_max` on
  `ulong(depthUint << 32 | lodIndex)`), or a portable two-pass 32-bit fallback; then a
  nearest-mode reject+resolve. Renders only the **first** visible cloud (the winner index
  alone doesn't identify a cloud).

### Point size

One knob, `configuration.pointSizing`, whose two cases carry exactly the parameters that
case uses — so a value that can't affect the picture isn't representable:

```swift
public enum PointSizing: Sendable, Hashable {
    case screenSpace(pixels: Float)
    case worldSpace(radius: Float, minimumPixels: Float = 1, maximumPixels: Float = 5)
}
```

```swift
// Screen space: every point is ~4 px across, at any distance.
rasteriser.configuration.pointSizing = .screenSpace(pixels: 4)

// World space: every point is a 0.01-unit-radius sphere, clamped to 1…5 px on screen.
rasteriser.configuration.pointSizing = .worldSpace(radius: 0.01, minimumPixels: 1, maximumPixels: 5)
```

- `.screenSpace(pixels:)` — a fixed on-screen diameter, uniform for every point regardless
  of depth or FOV. No distance falloff and **no pixel band**: there is nothing depth-varying
  to bound, and a stale `min == max` pair would otherwise silently override the diameter,
  which is why the case has no min/max parameters at all.
- `.worldSpace(radius:minimumPixels:maximumPixels:)` — `radius` is a **metric sphere radius**
  in scene units, projected to pixels as
  `2 · radius · (screenHeight/2 · projection[1][1]) / viewZ` (the `viewZ` divide is dropped
  under an orthographic projection, so apparent size stays constant). The result is clamped
  to `[minimumPixels, maximumPixels]`, with the lower bound itself floored at 1 px and the
  pair reordered if they are inverted.

Either way, the shader converts the diameter to a footprint radius as
`clamp(int(ceil(max(pointSize - 1, 0) * 0.5)), 0, 16)`. That **hard cap of 16** means a
splat can never exceed a ~33 px diameter no matter what you ask for — a runaway world-space
radius or an oversized screen-space value saturates silently rather than tanking fill rate.

Under `renderScale > 1` the pixel-valued parameters (`pixels`, `minimumPixels`,
`maximumPixels`) are multiplied by the render scale so the on-screen footprint is unchanged;
a world-space `radius` is metric and is left alone.

> **Migrating from 0.1.x** (`pointSizeMode` + `pointSizeScale` + `minimumPointSize` +
> `maximumPointSize`, e.g. a persisted `(mode, scale, min, max)` quadruple):
>
> ```swift
> config.pointSizing = mode == 1
>     ? .worldSpace(radius: scale, minimumPixels: min, maximumPixels: max)
>     : .screenSpace(pixels: scale)
> ```

`pointEdgeAntialiasing` (default `false`, `.highQualityAverage` only) weights each splat pixel
by its analytic circular coverage — a ~1 px soft edge — and the resolve emits that coverage as
output alpha, so disc silhouettes composite smoothly instead of showing hard aliased edges.
It routes the color pass through its per-point loop (skipping the SIMD-aggregation fast path),
a small throughput cost, and is far cheaper than `renderScale` supersampling.

### `RasteriserCapabilities`

```swift
public struct RasteriserCapabilities: Sendable {
    public let supportsApple9: Bool          // device.supportsFamily(.apple9)
    public let use64BitAtomics: Bool         // supportsApple9 && the runtime probe; overridable
    public let useIndirectDispatch: Bool     // == supportsApple9
    public let gpuFamilyDescription: String  // e.g. "Apple9"

    public init(device: MTLDevice, use64BitAtomics: Bool? = nil)
    public static func verify64BitAtomics(device: MTLDevice) -> Bool
    public static func cached64BitAtomicsSupport(device: MTLDevice) -> Bool
}
```

`useIndirectDispatch` gates whether the raster passes drive their thread count from the
GPU-written dispatch-args buffer (`dispatchThreadgroups(indirectBuffer:)`). Apple8 and
earlier (`AGXMetalG14X`, M1/M2 class) segfault inside
`executeIndirectKernelWithThreadgroupOptimization` on that call once a scene holds more than
one cloud — Metal API validation reports nothing, the arguments are legal — so those devices
fall back to a direct dispatch bounded by the CPU-side LOD capacity. The kernels already
early-out on `gid >= lodStats[2]`, so the surplus threads retire immediately.

`verify64BitAtomics` compiles and dispatches a tiny probe kernel doing
`atomic_max_explicit` on `atomic_ulong` against known inputs and checks the result, rather
than trusting `supportsFamily` alone — catching drivers/hardware that reject 64-bit buffer
atomics despite reporting Apple9.

As of 0.2.0 this **runs by default**: `init(device:use64BitAtomics:)` sets `use64BitAtomics`
to `supportsApple9 && cached64BitAtomicsSupport(device:)`, so a misreporting driver falls back
to the portable two-pass path on its own. `cached64BitAtomicsSupport` memoizes the probe per
`MTLDevice` (`registryID`-keyed) for the process lifetime — it commits a command buffer and
waits, so the first rasteriser built on a device pays a few milliseconds and the rest read the
cache. An explicit argument still wins over both, in either direction:

```swift
let rasteriser = PointRasteriser(context: context, use64BitAtomics: false) // force the fallback
```

## Amortization (`lodPointsPerFrame`)

`lodPointsPerFrame = 0` (default) re-runs the full LODSelect sweep every frame — simplest,
no extra memory, and cheap in the common case thanks to the per-(cloud, camera) skip cache
(see [LODSelect skip telemetry](#lodselect-skip-telemetry)). Setting it `> 0` amortizes
selection: at most that many **source points per cloud** are compacted per frame, resuming
from a persistent cursor across frames (a "sweep"), while the raster passes always read the
**front** set — the last fully *completed* sweep — from a double-buffered LOD set that's
lazily allocated the first time amortization turns on. The budget is approximate at batch
granularity (whole batches are processed until it is exceeded).

Tradeoffs:

- **2× LOD memory** once amortization is enabled (the second buffer set is never freed by
  turning the budget back to `0`).
- A sweep in flight can leave **empty space at frame edges** when the camera moves faster
  than a sweep completes — the reference's accepted tradeoff for the throughput win.
- The very first sweep for a freshly added/loaded cloud always runs un-amortized (full
  sweep), so a new cloud isn't blank while its first sweep builds. Same for the sweep
  immediately after an in-place replace.
- `restartLODSweep()` (on `PointRasteriser`, applies to every cloud, or per-cloud on
  `PointRasteriserPointCloud`) abandons the in-flight back sweep and restarts from batch 0
  next frame; the front set keeps rendering until the new sweep finishes. Call it on a
  camera teleport (fast cuts) so a stale front doesn't linger — selection-affecting config
  changes (`enableCLOD`, `lodBias`, `enableLODDither`) call it for you automatically.
- Poll `cloud.lodSweepProgress` / `lodCount` / `lodOverflow` / `lodOverflowed` for live
  telemetry (all CPU-readable, no GPU stall) — the example app's settings sheet does this
  every frame.

The sweep lifecycle itself (`LODChunk`, `planLODChunk`, `advanceSweep`,
`ensureDoubleBuffered`, `sweepCursor`, the front/back LOD buffer accessors) is **internal** as
of 0.2.0 — `PointRasteriser` is the only correct driver of it. `restartLODSweep()` stays
public on both `PointRasteriser` and `PointRasteriserPointCloud`:

```swift
public func restartLODSweep()
```

## Streaming (COPC / out-of-core)

The `SatinPointRasteriserStreaming` product bridges a SwiftPDAL `StreamingPointCloudSource`
(COPC over copc-lib/lazperf, via C++ interop) to a `PointRasteriserPointCloud` **slot pool**.
The renderer package stays free of PDAL/lazperf; the adapter is the only place the streaming
driver and the GPU residency pool meet. A target importing this product must build with
`.interoperabilityMode(.Cxx)`.

### Construction

```swift
import SatinPointRasteriser
import SatinPointRasteriserStreaming
import SwiftPDAL

let opts = StreamingOptions(
    maxInFlightLoads: cores * 16,
    decodeConcurrency: cores,
    driverTickInterval: .milliseconds(16),
    residencyPolicy: .frustumFirstThenHalo,   // or .distanceOnly
    alwaysResidentDepth: 2                    // source-native coarse pin
)
let source = try await SwiftPDAL.CopcStreamingPointCloudSource.open(url, options: opts)
source.setBudget(budgetBytes)

let cloud = StreamingAdapter.makeCloud(
    context: context,
    source: source.info,
    budgetBytes: budgetBytes            // sharingWith: N when several files stream at once
)
rasteriser.addPointCloud(cloud)

let adapter = StreamingAdapter(source: source, cloud: cloud)
adapter.coarsePinnedDepth = 2   // mirror alwaysResidentDepth (telemetry only)
```

**Direct rasterisation.** `makeCloud` creates a *direct* cloud by default
(`rasterisesDirectly: true`): the rasteriser culls its batches each frame and the depth and
colour passes decode points straight from the pool, with no compacted LOD set. A streamed
cloud draws nearly everything that is resident, so the LOD set would only add a second set
of buffers the size of the pool and a full re-select on every frame the camera moves. On a
1.69 B-point file at a 4 GB budget that was 10 GB of buffers and 41 ms per frame while
moving, against 15 ms direct. Every render mode, picking, displacement and tint work on a
direct cloud; `lodPointsPerFrame` does not apply to it, `lodCapacity` is 1, and `lodCount`
reports the points iterated (before the per-point dither test). Pass
`rasterisesDirectly: false` for the LOD-set route. The flag is also on
`PointRasteriserPointCloud.init(context:slotCapacity:pointsPerBatch:files:lodCapacity:rasterisesDirectly:label:)`,
where it defaults to `false`.

**Sizing the pool.** `makeCloud` does this for you; the arithmetic is also available on its
own, and both are documented so you can reason about the number:

```swift
public static func slotCapacity(
    for info: StreamingSourceInfo,
    budgetBytes: Int,
    sharingWith concurrentClouds: Int = 1
) -> Int

public static func makeCloud(
    context: Context,
    source info: StreamingSourceInfo,
    budgetBytes: Int,
    sharingWith concurrentClouds: Int = 1,
    lodCapacity: Int? = nil,
    rasterisesDirectly: Bool = true,
    label: String = "PointRasteriserPointCloud.Streaming"
) -> PointRasteriserPointCloud

public static let maxSlotCapacity = 65536       // threadgroup ceiling, across all clouds
public static let slotGranularityHeadroom = 2
```

```
bytesPerSlot = info.pointsPerBatch × info.bytesPerPoint
slots        = (budgetBytes / bytesPerSlot) × slotGranularityHeadroom
capacity     = min(slots, maxSlotCapacity / concurrentClouds)      // ≥ 1
```

Why each term: the driver clamps its wanted set by *bytes*, charging each node its actual
point count, while the pool allocates *whole slots* — every small or partial leaf node still
consumes a full slot, so a pool sized 1:1 against the byte budget exhausts before the source
stops admitting; the 2× headroom absorbs that waste. The ceiling bounds per-frame work rather
than memory (every slot gets a LODSelect threadgroup whether resident or not) and is divided
across the concurrently streaming clouds, so N clouds cost what one did. `budgetBytes` is
*this* source's budget — the same value you pass to `setBudget(bytes:)` — so split a
scene-wide budget before calling. Watch `starvedTickCount` and `.settled(.clamped(byPool:
true))` to know when you still undersized it.

**Coarse pinning** is owned by the source (`StreamingOptions.alwaysResidentDepth`): nodes at
depth ≤ D load coarse-first, never appear in an eviction delta, and are charged against the
byte budget — so a handful of shallow nodes blanket the scene at low density and "black
blocks" become "briefly coarse". The adapter's `coarsePinnedDepth` (default `2`, `-1` = none)
only mirrors it for the `pinnedResidentChunks` telemetry; it drives no residency decision.

### Driving it: `update` vs. `submit` + `pump`

```swift
public struct StreamingView {                    // one renderer camera + its viewport
    public let camera: Camera
    public let viewport: SIMD2<Float>
    public init(camera: Camera, viewport: SIMD2<Float>)
}

public func update(camera: Camera, viewport: SIMD2<Float>)  // == submit(camera:viewport:) then pump()
public func update(views: [StreamingView])                  // == submit(views:) then pump()
public func submit(camera: Camera, viewport: SIMD2<Float>)
public func submit(views: [StreamingView])
public func pump()
public func close()
```

`update(camera:viewport:)` is the per-frame call: submit the latest camera view as the
residency target, then apply the driver's delta and upload decoded chunks into the slot pool.

It is a convenience over the two halves, which are separately useful. `submit` only sets the
target; `pump` only polls the driver and drains the upload backlog. Splitting them lets an
offline or pre-roll path submit once and then pump repeatedly — yielding between ticks so the
decode workers actually run — until the frame is fully resident:

```swift
adapter.submit(camera: camera, viewport: viewport)
while !adapter.isCaughtUp {
    adapter.pump()
    try await Task.sleep(for: .milliseconds(16))
}
```

`submit(views:)` submits the **union** of several views as one residency target — a
multi-projection frame (CAVE walls plus floor, stereo eyes) or a camera-path look-ahead. A
node is wanted if any view sees it, at the detail the best-placed view needs. Size the budget
to hold the union; `residencyBudgetLimited` reports when it doesn't, and `totalPayloadBytes`
(`totalPoints × bytesPerPoint`) is the natural ceiling for a budget auto-raise — at that
budget every node is wanted, so `residencyBudgetLimited` can no longer be true.

`StreamingView` is deliberately not SwiftPDAL's `StreamingCameraView`: that type is the
already-projected form (world position, view-projection matrix, pixel scale), and deriving it
from a Satin `Camera` plus a drawable size is exactly what the adapter is for. Build
`StreamingCameraView` yourself (via `PointRasteriserStreamingProjection`) only if you are
talking to the source directly.

`close()` closes the source (idempotent on the source side) and drops the upload backlog,
clearing `uploadBlockedOnFullPool` and `notices` with it. `hasEverDroppedOversizedChunk`
survives — it records a pool sized too small, which closing does not fix.

### Residency state

```swift
public var isCaughtUp: Bool
public var residencyState: StreamingResidencyState
public var residencyBudgetLimited: Bool
public var totalPayloadBytes: Int
```

```swift
public enum StreamingResidencyState: Equatable, Sendable {
    case streaming
    case settled(StreamingResidencyCoverage)
}

public enum StreamingResidencyCoverage: Equatable, Sendable {
    case full
    case clamped(byBudget: Bool, byPool: Bool)
}
```

Read these after `pump()`. `isCaughtUp` is exactly `residencyState` being `.settled`, so the
typed form is a drop-in upgrade:

- **`.streaming`** — the source has not settled, or an upload backlog remains that is not
  pool-blocked.
- **`.settled(.full)`** — every wanted chunk for the submitted views is resident and
  uploaded.
- **`.settled(.clamped(byBudget: true, …))`** — settled, but the byte budget excluded
  frustum-visible candidates. Raise `setBudget(bytes:)`.
- **`.settled(.clamped(…, byPool: true))`** — settled, but the upload backlog is permanently
  blocked on a full slot pool. Nothing will be evicted to free a slot, so the overflow is
  un-placeable; this used to be visible only as a `pendingUploadCount` stuck above zero with
  no further progress. Raise the cloud's `slotCapacity` (or lower the budget).

Both clamp flags are independent and can co-occur. A clamped frame still counts as caught up
— a pre-roll loop must not wait for `.full` unless it is also willing to raise the budget.

```swift
public func setBudget(bytes: Int)
public func setTargetChunkScreenSize(_ pixels: Float)
```

`setTargetChunkScreenSize(_:)` live-retunes the residency scorer's target on-screen node size
(smaller = more detail); it re-scores on the next pass and leaves resident chunks alone.

### Upload budgets

```swift
public var maxChunkUploadsPerTick: Int = 128
public var maxUploadBytesPerTick: Int = 16 * 1024 * 1024
```

Each `pump()` drains the decoded-chunk backlog until **either** limit is reached, whichever
comes first. `maxUploadBytesPerTick` (16 MB by default) is the one that actually bounds the
render-thread hitch: a chunk's memcpy cost scales with its point count (~17 B/point), so a
chunk *count* says nothing about copy cost. `maxChunkUploadsPerTick` is a secondary cap.
Set either to `Int.max` to defer entirely to the other. **At least one chunk is always
admitted per tick**, so an oversized chunk can never park the backlog.

### Processing chunks in flight: `chunkTransform`

```swift
public typealias StreamingChunk = SwiftPDAL.ResidentChunk
public var chunkTransform: ((StreamingChunk) -> StreamingChunk?)?
```

The seam between *decoded* and *uploaded*. Set it and every chunk passes through your closure
on its way into the slot pool; the chunk you return is the one that lands, and `nil` drops the
chunk entirely. It exists so out-of-core per-chunk processing — recolour, filter, decimate,
displace — no longer requires forking the adapter.

What a transform may change:

- **Blob contents.** Rewrite `colors` (or the position packs) and the pool receives your
  bytes.
- **Point count and batch layout.** Return fewer points with rewritten `batches`; each
  batch's `firstPoint`/`numPoints` index into the *returned* blobs. Slot demand, the
  free-slot check and the per-tick byte budget are all measured **after** the transform, so
  decimating a chunk really does halve its cost here.
- Nothing about identity: residency bookkeeping keys on the **original** chunk's `id`
  whatever you return, so the source's later eviction of that node still frees the right
  slots. Leave `id` alone.

Dropping (`nil`) uploads nothing, consumes no slot, and is not retried; `isCaughtUp` still
settles normally. Chunks whose transform returns an empty `batches` array are treated the
same way.

Two conversions make it practical to re-pack a chunk with the core library's packer (which
emits `RasterBatch`) and hand back a `StreamingChunk`:

```swift
public extension RasterBatch { init(_ s: StreamingRasterBatch) }
public extension StreamingRasterBatch { init(_ b: RasterBatch) }
```

> **The closure runs on the pump thread**, inline in `update(...)` / `pump()`, once per chunk,
> bounded per tick by `maxChunkUploadsPerTick`. Keep it fast or the frame hitches — heavy work
> (a GPU graph evaluation, a full re-pack) belongs on your own queue, with a cheap lookup here
> feeding the result back in.

### Chunk lifecycle: `onChunkResident` / `onChunkEvicted`

```swift
public var onChunkResident: ((_ chunk: StreamingChunk, _ slots: [Int]) -> Void)?
public var onChunkEvicted:  ((_ id: ChunkID) -> Void)?

public func slots(for id: ChunkID) -> [Int]?
public var residentChunkIDs: Set<ChunkID> { get }
```

`chunkTransform` tells you *what* a chunk became; these tell you *where it went* and *when it
left*. `onChunkResident` fires immediately after a chunk's batches land in the pool, with the
chunk as uploaded (post-transform) and the slot indices it took in batch order — `slots[i]`
holds `chunk.batches[i]`. `onChunkEvicted` fires when those slots are released.

This is what makes **per-chunk consumer side tables** possible without forking the adapter's
bookkeeping. A host that computes something inside `chunkTransform` — an evaluated attribute
set, a recompaction permutation — cannot key it by slot from inside the transform, because
slots are only assigned afterwards. Keep the payload in a `[ChunkID: …]` dictionary, fill it
in `onChunkResident`, drop it in `onChunkEvicted`, and the table stays exactly in step with
the pool. That is enough to build an attribute inspector, or to map a
`PointRasteriser.pickPointIndex` result back through `slot → chunk → row`.

Rules worth knowing:

- `onChunkResident` fires **only for chunks that reached the pool** — never for one the
  transform dropped (`nil` or empty `batches`), and never for one the pool rejected.
- `onChunkEvicted` fires in exactly three situations: the source evicted the node; an
  `invalidateResidentChunks()` re-process retired the resident copy (a matching
  `onChunkResident` follows once the new payload lands — possibly on a later tick, and not at
  all if the new transform drops it); or a re-process freed the slots but the pool could not
  take the replacement, parking the chunk. It never fires for a decoded-but-never-uploaded
  chunk (there was no side-table entry), and **not on `close()`** — closing the adapter does
  not empty the pool.
- The key is always the **source's** chunk id. Since `chunkTransform` is required to leave
  `id` alone, `chunk.id` in the resident callback *is* the id `onChunkEvicted` will deliver.

`slots(for:)` and `residentChunkIDs` are the pull-based counterparts, for one-off queries
rather than a maintained table.

> Both callbacks run on the pump thread, inline in `pump()`, like `chunkTransform`. Keep them
> to a dictionary insert; if the table is read from another thread, guard it yourself.

### Re-processing the resident set: `invalidateResidentChunks()`

```swift
public var retainsRawChunks: Bool = false
@discardableResult public func invalidateResidentChunks() -> Int
public var pendingReprocessCount: Int { get }
```

When a graph edit changes what `chunkTransform` *does*, everything already in the pool is
stale. `invalidateResidentChunks()` re-runs the current transform over every retained chunk
and replaces its uploaded batches — **without going back to the source or the disk**. It
returns how many chunks were queued.

"Retained" is a superset of "resident": a chunk the *previous* transform filtered to nothing
is re-run too, so relaxing a filter brings it back with no re-stream. Chunks still waiting
their first upload are skipped — they will run the current transform when their turn comes.

**`retainsRawChunks` is required, and off by default.** SwiftPDAL's driver deliberately does
not retain decoded payloads (its residency bookkeeping holds ids and tick counters only —
keeping them "duplicated the entire resident set in host memory"), and the source protocol
offers no way to re-request an already-published chunk. So re-processing without a decode
round trip means *someone* has to hold the raw bytes. Setting `retainsRawChunks = true` makes
the adapter that someone — in one place, with the eviction bookkeeping already correct.
Retention follows the *source's* resident set (a retained payload is released when the source
evicts that node, or on `close()`), so the cost is roughly the streaming byte budget in extra
host memory (~17 B/point, plus any `extraScalars`); GPU memory is unchanged. With it off,
`invalidateResidentChunks()` is a **no-op returning `0`**. Retention is also not retroactive:
turning it on captures chunks that stream in from then on, not ones already resident — set it
before the first `pump()` if you want the whole resident set covered. Turning it off releases
everything retained, as does `close()`.

**Pacing.** Invalidated chunks are re-enqueued into the ordinary upload backlog, so
`maxUploadBytesPerTick` and `maxChunkUploadsPerTick` throttle the re-upload exactly as they
throttle a fresh stream: a large invalidate morphs across frames instead of hitching one.
Nothing changes on the GPU until you `pump()`; `pendingReprocessCount` (also counted in
`pendingUploadCount`) tracks the drain, and `isCaughtUp` / `residencyState` go back to
`.streaming` until it finishes.

Per chunk, on the tick its turn comes: the old slots are freed and `onChunkEvicted` fires,
then the transform runs and — if it returns a payload — the result is uploaded and
`onChunkResident` fires with the new slots. Slots are freed and refilled inside the same tick,
so the resident set never dips and no slot leaks. A transform that now drops the chunk simply
leaves it gone.

**Eviction wins.** If the source evicts a chunk while its re-process is still queued, the
queued copy is discarded, the retained bytes are released, and `onChunkEvicted` fires once —
not once per queued copy. Calling `invalidateResidentChunks()` again before the queue drains
is safe: nothing is enqueued twice, and a chunk still waiting picks up whatever
`chunkTransform` is installed when its turn arrives, so the last edit wins. A re-process does
**not** count toward `totalChunksEvicted`, which stays a count of source evictions.

### Replacing a processing fork

If you have forked `StreamingAdapter` to interpose a processing engine (decode → evaluate a
node graph → recompact → upload) and cache raw chunks for instant re-evaluation, the four
pieces above are that fork, unforked:

```swift
let adapter = StreamingAdapter(source: source, cloud: cloud)
adapter.retainsRawChunks = true          // the fork's rawCache, now in one place

adapter.chunkTransform = { chunk in      // decode → evaluate → recompact → repack
    guard let evaluated = engine.evaluate(graphs, chunk) else { return nil }
    sideTable.stage(chunk.id, evaluated) // stash the evaluated set + permutation
    return evaluated.packedChunk         // nil / empty batches = filtered to nothing
}
adapter.onChunkResident = { chunk, slots in sideTable.commit(chunk.id, slots: slots) }
adapter.onChunkEvicted  = { id in sideTable.remove(id) }

// A modifier-stack edit: swap the graphs and re-run over the resident set.
graphs = newGraphs
adapter.invalidateResidentChunks()       // drains across the next few pumps
```

The mapping from a typical fork:

| Fork member | Package equivalent |
| --- | --- |
| `processAndAdd` / `addRaw` (decode → evaluate → upload) | `chunkTransform` |
| `rawCache` | `retainsRawChunks` |
| `reapplyStack` + `reprocessQueue` + `drainReprocessQueue` | `invalidateResidentChunks()` + the ordinary `pump()` drain |
| `slotsByChunk` | `onChunkResident` / `onChunkEvicted`, or `slots(for:)` |
| `evaluatedCache`, `permByChunk`, `residentRevision` | your own dictionary, maintained from the two callbacks |
| `pendingAdd` + `addPerTick` | `maxUploadBytesPerTick` / `maxChunkUploadsPerTick` |
| `lastError` | `notices` (typed, per-tick) + `hasEverDroppedOversizedChunk` |

What stays yours: the engine, the side tables themselves, and any revision counter your
inspector wants — bump it in the callbacks. The adapter owns residency, slots, pacing and
telemetry; it does not own your attribute model.

> `chunkTransform` runs on the pump thread. A fork that ran a heavy graph evaluation inline
> had the same property, so this is not a regression — but it is the reason to keep the
> transform a cheap lookup into results your own queue produced, if you can.

### Telemetry

`telemetry` returns a `Sendable` snapshot of everything below in one read, which is the
preferred way to feed a per-frame HUD:

```swift
public var telemetry: StreamingResidencyTelemetry
```

```swift
public struct StreamingResidencyTelemetry: Sendable {
    public var state: StreamingResidencyState
    public var poolCapacity: Int            // cloud.batchCount
    public var freeSlots: Int               // cloud.freeSlotCount
    public var residentChunks: Int
    public var residentPoints: Int
    public var pinnedResidentChunks: Int
    public var pendingUploadCount: Int
    public var decodeInFlight: Int
    public var decodePendingRequests: Int
    public var decodedPointsPerSecond: Double
    public var totalChunksUploaded: Int
    public var totalChunksEvicted: Int
    public var totalPendingDroppedByEviction: Int
    public var starvedTickCount: Int
    public var notices: [StreamingNotice]
    public var hasEverDroppedOversizedChunk: Bool
}

public static func merged(_ snapshots: [StreamingResidencyTelemetry]) -> StreamingResidencyTelemetry
```

The memberwise `init` is **internal** — the adapter is the only producer. `merged` is the
scene-wide roll-up for a host running one adapter per open file: counts sum, flags OR,
`notices` concatenate de-duplicated in order, and `state` is the *weakest* member state (one
`.streaming` adapter makes the scene `.streaming`; a clamp flag set anywhere sets it in the
result). Merging an empty array yields an all-zero `.settled(.full)` snapshot.

The same values are readable individually on the adapter (`residentChunks`, `residentPoints`,
`pinnedResidentChunks`, `pendingUploadCount`, `decodeInFlight`, `decodePendingRequests`,
`decodedPointsPerSecond`, `totalChunksUploaded`, `totalChunksEvicted`,
`totalPendingDroppedByEviction`, `starvedTickCount`, `uploadBlockedOnFullPool`, `notices`,
`hasEverDroppedOversizedChunk`).

> **Threading.** `StreamingAdapter` is not thread-safe, and none of these counters are
> synchronized — `pump()` mutates them directly. Read the telemetry (snapshot or individual
> properties) on the same thread that calls `pump()`.

Distinctions worth knowing:

- `pendingUploadCount` is the adapter's **GPU upload** backlog (decoded, not yet memcpy'd
  into the pool). `decodePendingRequests` / `decodeInFlight` are the *source's* decode
  pipeline.
- `totalPendingDroppedByEviction` counts decoded chunks the source evicted before they were
  uploaded (the camera moved on) — lost refinement work, a signal that the budget or the
  camera speed is out of balance.
- `starvedTickCount` is cumulative; `uploadBlockedOnFullPool` is the current verdict.

> **`notices` and `uploadBlockedOnFullPool` are per-tick signals, not sticky state.** Both
> are cleared at the top of every `pump()` (and by `close()`) and re-established only if the
> condition still holds. Read them as "what happened on the most recent tick" — a one-off
> squeeze can no longer pin a stale warning, or a stale `.clamped(byPool: true)` verdict, on a
> per-frame HUD forever. Conversely, do not treat `notices.isEmpty` as "no problem ever
> happened": for the lifetime view use the cumulative `starvedTickCount` and the latched
> `hasEverDroppedOversizedChunk`.

```swift
public enum StreamingNotice: Equatable, Sendable, CustomStringConvertible {
    case slotPoolFull(capacity: Int)
    case chunkExceedsPoolCapacity(needed: Int, capacity: Int)
}

public private(set) var notices: [StreamingNotice]
public private(set) var hasEverDroppedOversizedChunk: Bool
```

- `.slotPoolFull` — every slot is occupied and nothing was evicted this tick. The chunk stays
  queued and is **retried** on a later tick.
- `.chunkExceedsPoolCapacity` — one chunk needs more slots than the pool has in total, so no
  eviction can ever place it: the chunk is **dropped**, not retried. Pure misconfiguration.
  Because that notice can flash past in a single frame while the resulting hole in the scene
  persists, `hasEverDroppedOversizedChunk` latches it for the adapter's lifetime (`close()`
  does not clear it).

Each notice conforms to `CustomStringConvertible`, so `notice.description` is the HUD string
the old `lastError` used to hand you.

### `PointRasteriserStreamingProjection`

```swift
public enum PointRasteriserStreamingProjection {
    @inlinable
    public static func screenSpacePixelScale(
        viewportHeight: Float,
        projectionMatrix: simd_float4x4
    ) -> Float
}
```

Converts renderer camera state into the screen-space pixel scale SwiftPDAL's residency scorer
expects: `viewportHeight × 0.5 × projectionMatrix[1][1]`. The adapter uses it internally for
`submit(...)`; it is public for callers building `StreamingCameraView` values directly.

## Loading PLY

```swift
// CPU pack (Sendable result, safe to build off the main thread):
let packed = try PLYPointCloudLoader.load(url: url)
let packed = try PLYPointCloudLoader.parse(data)

// Parse only — positions + colors, no pack. The front half of the GPU fast path:
let (positions, colors) = try PLYPointCloudLoader.loadArrays(url: url)
let (positions, colors) = try PLYPointCloudLoader.parseArrays(data)

// GPU fast path: parse, then pack on the GPU straight into a cloud.
let cloud = try PLYPointCloudLoader.loadCloudGPU(
    url: url,
    context: context,
    packer: packer,
    queue: queue
)
```

Full signatures:

```swift
public static func load(url: URL, pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
                        shuffleBatches: Bool = true) throws -> PackedPointCloud
public static func parse(_ data: Data, pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
                         shuffleBatches: Bool = true) throws -> PackedPointCloud
public static func parseArrays(_ data: Data) throws -> (positions: [SIMD3<Float>], colors: [SIMD4<Float>])
public static func loadArrays(url: URL) throws -> (positions: [SIMD3<Float>], colors: [SIMD4<Float>])

public static func loadCloudGPU(
    url: URL,
    context: Context,
    packer: GPUPacker,
    queue: MTLCommandQueue,
    pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
    lodCapacity: Int? = nil,
    shuffle: Bool = true,
    label: String = "PointRasteriserPointCloud"
) throws -> PointRasteriserPointCloud
```

`loadCloudGPU` replaces a multi-minute CPU pack for large clouds and is the recommended path
whenever you have a device. Errors are `PLYPointCloudLoaderError`.

Supported: `format ascii 1.0` and `format binary_little_endian 1.0`; required vertex
properties `x`/`y`/`z`; optional `red`/`green`/`blue` (or `r`/`g`/`b`,
`diffuse_red`/`diffuse_green`/`diffuse_blue`), normalized to `[0, 1]` per their declared
scalar type. Points default to white if no color properties are present. Not supported:
`list` properties, big-endian formats.

## GPU packing (`GPUPacker`)

`GPUPacker` runs the whole pack on the GPU — global bounds → Morton key → LSD radix sort →
gather → LOD voxel occupancy → per-batch AABB → stable level bucketing → shuffled finalize —
writing the quantized layout directly into a cloud's source buffers. No CPU pack, no Swift
arrays.

```swift
public init(
    device: MTLDevice,
    lodLevels: Int = PointCloudPacker.defaultLODLevels,
    coarseVoxelDivisions: Int = PointCloudPacker.defaultCoarseVoxelDivisions
) throws

public func pack(
    positions: MTLBuffer,        // float3, 16-byte stride
    colors: MTLBuffer,           // float4 RGBA in [0,1], 16-byte stride
    count: Int,
    shuffle: Bool = true,
    into cloud: PointRasteriserPointCloud,
    commandBuffer: MTLCommandBuffer
)

public func lastBounds() -> (min: SIMD3<Float>, max: SIMD3<Float>)?
public static func batchCount(count: Int, pointsPerBatch: Int) -> Int
public static let radixTileSize: Int    // 1024
public static let lodCellCap: Int       // 268_435_456
```

Errors from `init` are `GPUPackerError`. Note the initializer takes a `device:` — the sibling
package's `GPUPacker(context:)` shape is gone.

Raw `pack(...)` is the low-level entry point: the caller commits the command buffer, waits,
then calls `cloud.adoptGPUBatchBounds(boundsMin:boundsMax:)` with `packer.lastBounds()` to
sync the CPU batch mirror (AABBs, `numPoints`, cumulative LOD counts) and bump
`contentGeneration`. Most callers should instead use one of the factories, which wire the
whole flow up and commit/wait for you:

```swift
public static func gpuPacked(
    context: Context, packer: GPUPacker, queue: MTLCommandQueue,
    positions: MTLBuffer, colors: MTLBuffer, count: Int,
    pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
    lodCapacity: Int? = nil, shuffle: Bool = true,
    label: String = "PointRasteriserPointCloud"
) -> PointRasteriserPointCloud

public static func gpuPacked(
    context: Context, packer: GPUPacker, queue: MTLCommandQueue,
    positions: [SIMD3<Float>], colors: [SIMD4<Float>],
    pointsPerBatch: Int = pointRasteriserThreadsPerGroup * 80,
    lodCapacity: Int? = nil, shuffle: Bool = true,
    label: String = "PointRasteriserPointCloud"
) -> PointRasteriserPointCloud
```

…or, for a cloud that already exists, the in-place
`replacePackedPointCloud(packer:queue:positions:colors:count:shuffle:)` overload above. Both
factories are built on that same replace, so first-build and reload share one code path.

## Fixture data

```swift
let packed = PointCloudFixtures.cubeGrid(pointsPerAxis: 24)

let packed = PointCloudPacker.pack(
    positions: positions,
    colors: colors,
    pointsPerBatch: pointRasteriserThreadsPerGroup * 80,
    lodLevels: PointCloudPacker.defaultLODLevels,
    coarseVoxelDivisions: PointCloudPacker.defaultCoarseVoxelDivisions,
    shuffleBatches: true   // Magnopus inter-wave-contention mitigation; false preserves strict Morton order
)
```

`pack(...)` computes bounds → Morton-sorts → assigns a per-point LOD level → buckets each
batch slice level-ascending → quantizes each point to 30 bits relative to its batch's AABB →
(unless disabled) shuffles the batch order. `PointCloudPacker.decodePosition30Bit(pointIndex:batch:packed:)`
is the CPU-side decode reference for tests.

## Layout constants

```swift
PointRasteriserLayout.rasterBatchStride    == 64
PointRasteriserLayout.rasterFileStride     == 256
PointRasteriserLayout.rasterPixelStride    == 20   // 5 × uint, 4-B aligned
PointRasteriserLayout.dispatchArgsStride   == 12
LODCloudLayout.positionStride              == 12   // packed_float3
LODCloudLayout.colorStride                 == 4    // packed RGBA8
LODCloudLayout.sourceIndexStride           == 4

pointRasteriserThreadsPerGroup             == 128
pointRasteriserSteps30Bit                  == 1_073_741_824
pointRasteriserMask10Bit                   == 1_023
```

`RasterPixel` is now five `UInt32`s — `depth`, `red`, `green`, `blue`, `count` — where
`count` doubles as the coverage/alpha accumulator: a plain point count in the opaque path,
Σα in fixed point under weighted-blended OIT and edge antialiasing. (The separate `weight`
and `padding` fields, and the 32-byte stride, are gone.)

## Runtime notes

- Kernels compile at runtime from the `Pipelines` resource bundle via `MetalFileCompiler`
  (`Bundle.module`), same pattern as the sibling — shader errors surface when a pipeline is
  first built (typically at `PointRasteriser.setup()`/first `encode`), not at `swift test`.
  Override the bundle location with `PointRasteriserResources.pipelinesURL` (one knob for
  every kernel: passes, `GPUPacker`, and the capability probe) if you vend the resources
  yourself — set it before constructing anything. A pipeline that
  fails to build is reported through [Diagnostics](#diagnostics) the first time its pass is
  asked to encode.
- `PointRasteriser` caches per-viewport GPU resources (pixel buffer, resolve/hole-fill
  textures, nearest-mode scratch buffers) keyed by integer pixel size, LRU-capped at 4, so
  alternating render sizes (e.g. a live drawable vs. an offscreen benchmark target) don't
  reallocate every frame. `renderScale` participates in that key.
- Reverse-Z depth throughout, consistent with Satin's convention.
- The 64-bit nearest fast path requires `MTLGPUFamily.apple9`; everywhere else uses the
  portable 32-bit two-pass fallback automatically. Indirect dispatch is likewise Apple9+ only
  (see `RasteriserCapabilities.useIndirectDispatch`).

## Version notes

### 0.2.0 — breaking

A surface-shrink pass. Nothing changed on the GPU side: the `scr_*` sketch preamble (pinned
byte-for-byte by a test), the `DisplacementPass`/`TintPass` buffer slots, and the
`RasterBatch` byte layout are all unchanged.

| Removed / renamed | Replacement |
| --- | --- |
| `PointRasteriserConfiguration.pointSizeMode` / `.minimumPointSize` / `.maximumPointSize` / `.pointSizeScale` (fields **and** `init` parameters) | `pointSizing: PointSizing` — `.screenSpace(pixels:)` or `.worldSpace(radius:minimumPixels:maximumPixels:)` |
| `PointSizeMode` (public enum) | internal — the modes are the `PointSizing` cases |
| `PointRasteriserConfiguration.applyDisplacement` (field **and** `init` parameter) | `DisplacementPass.encode()`/`.disable()` slot ownership; read `PointRasteriser.isDisplacementActive` |
| `PointRasteriserConfiguration.applyTint` (field **and** `init` parameter) | `TintPass.encode()`/`.disable()` slot ownership; read `PointRasteriser.isTintActive` |
| `PointRasteriserConfiguration.tintAlphaIsCoverage` (field **and** `init` parameter) | `TintPass.alphaIsCoverage` (unchanged, travels with the slot claim); read `PointRasteriser.isTintAlphaCoverage` |
| `PackedPointCloudFixtures.pack` / `.decodePosition30Bit` / `.defaultLODLevels` / `.defaultCoarseVoxelDivisions` | `PointCloudPacker.…` |
| `PackedPointCloudFixtures.cubeGrid(pointsPerAxis:)` | `PointCloudFixtures.cubeGrid(pointsPerAxis:)` |
| `shuffleBatches(_:)` (module-scope function) | internal — use `pack(shuffleBatches:)` |
| `PointRasteriser.pipelinesURL`, `RasteriserCapabilities.pipelinesURL` | `PointRasteriserResources.pipelinesURL` |
| `PointRasteriserPointCloud.pointCount` | `residentPointCount` |
| `PointRasteriserPointCloud.reserveContiguousSlots(count:)` | `reserveContiguousSlots(_:)` |
| `PointRasteriserPointCloud.frontLodSourceIndex(at:)` | `frontLODSourceIndex(at:)` |
| `RasterBatch.padding3…padding6` | `lodCum01`, `lodCum23`, `lodCum45`, `lodCum67` (same bytes, same offsets) |
| `VisibleBatch`, `PointRasteriserLayout.visibleBatchStride` | removed — the cull pass they described no longer exists |
| `PointRasteriserPointCloud.addBatches(…)` returning `[Int]` | `throws(SlotPoolError) -> [Int]` — data-dependent failures no longer trap |
| `StreamingAdapter.submit(cameras: [(camera:viewport:)])` | `submit(views: [StreamingView])` |
| `StreamingAdapter.lastError: String?` | `notices: [StreamingNotice]` (+ latched `hasEverDroppedOversizedChunk`) |
| `StreamingResidencyTelemetry.lastError` | `.notices` / `.hasEverDroppedOversizedChunk` |
| `StreamingResidencyTelemetry.init(…)` (15-param public memberwise) | internal — the adapter is the only producer |

Also now internal (they were never usable from outside without breaking the rasteriser's
invariants): all thirteen pass processor classes (`ClearProcessor`, `DepthPassProcessor`,
`LODSelectProcessor`, …), the front/back LOD buffer accessors, `sweepCursor`, `hasFrontData`,
`LODChunk`, `planLODChunk`, `advanceSweep`, `ensureDoubleBuffered`, `updateFiles`,
`filesBuffer`, `filesBufferOffset`, `filesBufferSlotCount`.

Added:

- `PointRasteriserConfiguration.validate() -> [PointRasteriserDiagnostic]` — warns about
  representable-but-inert combinations; the rasteriser runs it on every configuration change
  and routes the result through its diagnostics channel (tagged `"Configuration"`).
- `PointRasteriser.isDisplacementActive` / `.isTintActive` / `.isTintAlphaCoverage`.
- `SlotPoolError` — `insufficientFreeSlots` / `batchExceedsSlotCapacity` / `sourceDataTooSmall`,
  all validated before `addBatches` mutates anything, so a throw leaves the pool untouched.
- `StreamingView`, `StreamingAdapter.update(views:)`, `StreamingNotice`.
- `StreamingResidencyTelemetry.merged(_:)` — scene-wide roll-up across N adapters.
- `StreamingAdapter.makeCloud(context:source:budgetBytes:sharingWith:lodCapacity:label:)` and
  `slotCapacity(for:budgetBytes:sharingWith:)` — the pool-sizing formula every consumer was
  hand-rolling, plus `maxSlotCapacity` / `slotGranularityHeadroom`.
- `StreamingAdapter.chunkTransform` — per-chunk processing seam between decode and upload,
  with `StreamingChunk` and the `RasterBatch` ⇄ `StreamingRasterBatch` conversions.

Behavioural changes:

- **Effect activation is per pass, not rasteriser-global.** `DisplacementPass.disable()` /
  `TintPass.disable()` now release the effect **only if the calling pass currently holds
  it**, so a pass can no longer switch off another pass's effect and calling `disable()`
  every frame on idle passes is harmless. The disable-the-loser-first ordering that 0.1.x
  required is no longer needed. Slot lifetime is unchanged (persists until released or
  claimed by another pass).
- Configuration-derived uniforms now reach the pass processors from a **single** push point
  driven by `update(...)`. Previously the `configuration` setter pushed a partial, *unscaled*
  copy of the point sizes, which under `renderScale > 1` could render a frame at the wrong
  footprint.
- `RasteriserCapabilities` now runs the 64-bit-atomics probe (cached per device) instead of
  trusting `supportsFamily(.apple9)` alone — see `RasteriserCapabilities` above.
- **`StreamingAdapter` documents a single-thread contract instead of adopting `@MainActor`.**
  One thread owns an adapter — every call and every telemetry read (and `chunkTransform`)
  happens there. Isolation was deliberately *not* added: hosts drive `update(...)` from the
  render thread, and `@MainActor` would force a hop on the hottest path.

### 0.1.x

These docs describe the **post-0.1.12 working tree** — the tagged 0.1.12 release plus the
in-flight changes on top of it. Relative to 0.1.12 the notable API-visible deltas documented
here are:

- `RasterPixel` lost its `weight` and `padding` fields; `PointRasteriserLayout.rasterPixelStride`
  is now `20` (was `32`), and `count` carries the coverage accumulator.
- `PointRasteriserPointCloud.lodSweepProgress` now reports `1` when idle or complete instead
  of `0` (a zero cursor with front data is no longer indistinguishable from "not started").
- `StreamingAdapter.maxUploadBytesPerTick` (default 4 MB) joins `maxChunkUploadsPerTick` as
  the primary per-tick upload bound.
- `StreamingAdapter.lastError` (now `notices`) and `uploadBlockedOnFullPool` are cleared at
  the top of every `pump()` and by `close()` — per-tick signals rather than sticky state.

Earlier in the 0.1.x line, and also documented here rather than in the original 0.1.0 API
notes: `PointRasteriserConfiguration.lodCapacity` was removed in favour of the per-cloud
`lodCapacity` parameter; `enablePointRejection` defaults to `false`; `.screenSpace`
point sizing takes its scale as a literal pixel diameter and ignores the min/max
clamp (0.2.0 made that structural — see `PointSizing`); and `renderScale`, `pointEdgeAntialiasing`, the in-place `replacePackedPointCloud`
overloads, the slot-pool API, `GPUPacker`, and the `SatinPointRasteriserStreaming` product
were all added.
