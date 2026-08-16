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
renderer.draw(
    renderPassDescriptor: renderPassDescriptor,
    commandBuffer: commandBuffer,
    scene: scene,
    camera: camera
)

rasteriser.draw(
    renderPassDescriptor: renderPassDescriptor,
    commandBuffer: commandBuffer
)
```

There is also a viewport-scoped composite for stereo / sub-rect offline rendering, which
forwards to Satin's `PostProcessEncoder.draw(viewports:)` (same depth-aware vs.
always-on-top branching):

```swift
rasteriser.draw(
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

#### Diagnostics

```swift
public private(set) var diagnostics: [PointRasteriserDiagnostic]
public var onDiagnostic: ((PointRasteriserDiagnostic) -> Void)?

public struct PointRasteriserDiagnostic: Sendable, Hashable, CustomStringConvertible {
    public enum Severity: Sendable, Hashable { case warning, error }
    public let severity: Severity
    public let pass: String     // "DepthPass", "LODSelect", a cloud's label, …
    public let message: String
    public var description: String { "[\(pass)] \(message)" }
}
```

Non-fatal setup/usage problems the rasteriser detected. The rasteriser renders what it can;
diagnostics tell you what silently isn't working — a kernel-name mismatch, a shader that
failed to compile, a uniform name (or type) that doesn't match the kernel's, or `encode`
called before the first `update`. All of those otherwise present as a black screen or a dead
knob with no other signal.

**`diagnostics.isEmpty` after the first `encode(_:)` means everything compiled and every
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
let packed = PackedPointCloudFixtures.cubeGrid(pointsPerAxis: 64)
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
public var pointCount: Int                        // alias for residentPointCount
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
public private(set) var sweepCursor: Int
```

`lodSweepProgress` has three states, because the cursor alone is ambiguous (it resets to 0 on
completion):

- `0` — no front data yet; the first sweep has never completed.
- `(0, 1)` — a back sweep is in flight, `sweepCursor / batchCount` of the way through.
- `1` — idle or complete: there is front data and no partial sweep outstanding.

Picking support:

```swift
public func frontLodSourceIndex(at lodIndex: Int) -> UInt32?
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
) -> [Int]                                        // -> chosen slot index per input batch

public func removeBatches(slots: [Int], commit: Bool = true)
public func clearAllBatches()
public func commitBatchUpdates()

@discardableResult
public func reserveContiguousSlots(count n: Int) -> Int?
```

Each input `batches[i]` describes a contiguous run starting at `batches[i].firstPoint` in the
supplied blobs; the run is copied into a free slot and its `firstPoint`/`state` are rewritten.
Pass `commit: false` for a burst of add/remove calls and publish once with
`commitBatchUpdates()` — that's one `batchesBuffer` upload instead of N.
`reserveContiguousSlots(count:)` claims a contiguous run of free slots (for a GPU write that
needs one destination range) and returns the first slot index, or `nil` if no such run
exists. All four `precondition(isSlotPool)`.

Mutations are safe against an in-flight amortized sweep: they only touch the source and
**back** buffers, and LODSelect gates on each batch's `state`. The one accepted staleness is
that a batch removed *behind* the sweep cursor leaves its already-appended points in the back
set until the next full sweep re-selects without it.

### Per-point displacement (animated noise, deformers, jitter)

`PointRasteriserPointCloud.displacementBuffer` is an optional `MTLBuffer` of `float3` deltas
(stride 16, one entry per pack-order point index). When
`PointRasteriserConfiguration.applyDisplacement == true`, the depth and color passes add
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
public private(set) var lastError: PassError?       // typealias for PointRasteriserPassError
```

`DisplacementPass` owns the pipeline build (with `MetalFileCompiler` live reload when
`live: true`), auto-allocates `displacementBuffer` on first encode, and flips
`configuration.applyDisplacement = true` for you. With `cloud: nil` it dispatches for **every**
cloud on the rasteriser, each with its own auto-allocated buffer. Call `pass.disable()` to
flip the flag back off without tearing the pass down.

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
    // ...padding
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
- **Pack-order indexing.** `pointIndex` is the same index `frontLodSourceIndex(at:)` returns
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
index). When `PointRasteriserConfiguration.applyTint == true`, the color pass composes
`final = mix(stored.rgb, tint.rgb, tint.a)`:

- `tint.a == 0` — pass-through (no visual change).
- `tint.a == 1` — full color replacement.
- `tint.a < 0` — discard sentinel; the point contributes nothing (a pixel covered only by
  such points ends up transparent).

Driven the same way as displacement, via `TintPass` (same initializer shape, with
`kernelName: String = "computeTint"`):

```swift
let tint = TintPass(rasteriser: rasteriser, kernelURL: url, live: true)
tint.encode(commandBuffer: commandBuffer)   // flips configuration.applyTint = true
```

Set `tint.alphaIsCoverage = true` to opt into **translucent defocus** (weighted-blended
OIT): the kernel writes a circle-of-confusion into `tints[i].a`, and the rasteriser then
treats those points as translucent (skip depth write, accumulate coverage-weighted) instead
of a color mix. This flips `PointRasteriserConfiguration.tintAlphaIsCoverage` on encode —
see the [Depth of field recipe](#depth-of-field-recipe) below, which combines this with
`DisplacementPass`.

`TintPass` carries the same `isReady` / `lastError` build state as `DisplacementPass` (see
[Pass build state](#pass-build-state-isready--lasterror)), reporting failures to the
diagnostics channel tagged `"TintPass"`.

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
) -> UInt32?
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

CPU-side packed point data, produced by `PackedPointCloudFixtures.pack(...)` or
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
    public var pointSizeMode: PointSizeMode               // .screenSpace | .worldSpace
    public var minimumPointSize: Float                    // .worldSpace only
    public var maximumPointSize: Float                    // .worldSpace only
    public var pointSizeScale: Float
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
    public var applyDisplacement: Bool                     // owned by DisplacementPass.encode()/disable()
    public var applyTint: Bool                             // owned by TintPass.encode()/disable()
    public var tintAlphaIsCoverage: Bool                   // owned by TintPass.alphaIsCoverage
    public var motionBlur: Float
    public var motionBlurSamples: Int
    public var motionBlurMaxSpread: Float
    public var pointEdgeAntialiasing: Bool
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
| `colorizeOverdraw` | `false` | `applyDisplacement` | `false` |
| `pointSizeMode` | `.screenSpace` | `applyTint` | `false` |
| `minimumPointSize` | `1.0` | `tintAlphaIsCoverage` | `false` |
| `maximumPointSize` | `5.0` | | |
| `pointSizeScale` | `5.0` | | |

> **Initializer parameter order is deliberately *not* declaration order.** The shared fields
> come first in Satin-ComputeRasteriser's `ComputeRasteriserConfiguration.init` order, with
> the PointRasteriser-only additions (`enableSimdAggregation`, `lodPointsPerFrame`,
> `enablePointRejection`, `rejectionConeThreshold`, `pointEdgeAntialiasing`) appended at the
> end. Swift requires supplied arguments to follow declaration order even when everything is
> defaulted, so this is what lets sibling-style call sites compile unchanged. If a call fails
> to compile with "argument out of order", check the initializer, not the struct body.

> **`applyDisplacement` / `applyTint` / `tintAlphaIsCoverage` are pass-managed.** Setting
> them directly works, but the intended flow is: construct a `DisplacementPass`/`TintPass`,
> call `.encode(commandBuffer:)` each frame you want the effect active (it flips the flag on
> for you) and `.disable()` when you don't (flips it off). If you rebuild `configuration`
> from scratch each frame, simply omit these three from your rebuild — the pass's
> `encode()`/`disable()` call, made later in the same frame before the rasteriser consumes
> them, is authoritative.

Modes:

- `.highQualityAverage` — LODSelect → depth → color → reject+resolve → hole fill. All
  visible clouds contribute. The only mode that honors displacement, tint, motion blur and
  edge antialiasing.
- `.nearestPoint` — single 64-bit packed-atomic winner pass on Apple9+ (`atomic_max` on
  `ulong(depthUint << 32 | lodIndex)`), or a portable two-pass 32-bit fallback; then a
  nearest-mode reject+resolve. Renders only the **first** visible cloud (the winner index
  alone doesn't identify a cloud).

### Point size

> **This is the single easiest thing to get wrong.** In `.screenSpace` mode,
> `pointSizeScale` **is** the on-screen pixel diameter, and `minimumPointSize` /
> `maximumPointSize` are **ignored**. They only apply in `.worldSpace`.

```swift
// Screen space: every point is ~4 px across, at any distance.
rasteriser.configuration.pointSizeMode = .screenSpace
rasteriser.configuration.pointSizeScale = 4

// World space: every point is a 0.01-unit-radius sphere, clamped to 1…5 px on screen.
rasteriser.configuration.pointSizeMode = .worldSpace
rasteriser.configuration.pointSizeScale = 0.01
rasteriser.configuration.minimumPointSize = 1
rasteriser.configuration.maximumPointSize = 5
```

- `.screenSpace` — `pointSize = pointSizeScale`, a fixed on-screen diameter in pixels,
  uniform for every point regardless of depth or FOV. No distance falloff, no min/max clamp.
  Clamping was removed deliberately: there is no depth-varying size to bound, and a stale
  `minimumPointSize == maximumPointSize` pair would otherwise silently override
  `pointSizeScale` entirely. If you are carrying `minimumPointSize`/`maximumPointSize` UI
  state, expect it to do nothing in this mode.
- `.worldSpace` — `pointSizeScale` is a **metric sphere radius** in scene units, projected
  to pixels as `2 · pointSizeScale · (screenHeight/2 · projection[1][1]) / viewZ` (the
  `viewZ` divide is dropped under an orthographic projection, so apparent size stays
  constant). The result is clamped to `[minimumPointSize, maximumPointSize]`, with the lower
  bound itself floored at 1 px and the pair reordered if they are inverted.

Either way, the shader converts the diameter to a footprint radius as
`clamp(int(ceil(max(pointSize - 1, 0) * 0.5)), 0, 16)`. That **hard cap of 16** means a
splat can never exceed a ~33 px diameter no matter what you set `pointSizeScale` to — a
runaway world-space radius or an oversized screen-space value saturates silently rather than
tanking fill rate.

`pointEdgeAntialiasing` (default `false`, `.highQualityAverage` only) weights each splat pixel
by its analytic circular coverage — a ~1 px soft edge — and the resolve emits that coverage as
output alpha, so disc silhouettes composite smoothly instead of showing hard aliased edges.
It routes the color pass through its per-point loop (skipping the SIMD-aggregation fast path),
a small throughput cost, and is far cheaper than `renderScale` supersampling.

### `RasteriserCapabilities`

```swift
public struct RasteriserCapabilities: Sendable {
    public let supportsApple9: Bool          // device.supportsFamily(.apple9)
    public let use64BitAtomics: Bool         // defaults to supportsApple9; overridable
    public let useIndirectDispatch: Bool     // == supportsApple9
    public let gpuFamilyDescription: String  // e.g. "Apple9"

    public init(device: MTLDevice, use64BitAtomics: Bool? = nil)
    public static func verify64BitAtomics(device: MTLDevice) -> Bool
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
`atomic_fetch_max_explicit` on `atomic_ulong` against known inputs and checks the result,
rather than trusting `supportsFamily` alone — catching drivers/hardware that reject 64-bit
buffer atomics despite reporting Apple9. It is a **diagnostic helper, not called by default**:
`init(device:use64BitAtomics:)` defaults `use64BitAtomics` to `supportsApple9` without
probing. Run it yourself if you want empirical confirmation, then pass the result through
`PointRasteriser.init(context:label:use64BitAtomics:)` to force the portable fallback:

```swift
let ok = RasteriserCapabilities.verify64BitAtomics(device: context.device)
let rasteriser = PointRasteriser(context: context, use64BitAtomics: ok)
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

The sweep lifecycle is public if you want to drive it yourself:

```swift
public struct LODChunk: Sendable {
    public let firstBatch: Int
    public let batchCount: Int
    public let startsSweep: Bool
    public let completesSweep: Bool
}

public func planLODChunk(pointBudget: Int) -> LODChunk
public func advanceSweep(after chunk: LODChunk)
public func restartLODSweep()
public func ensureDoubleBuffered()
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
    maxInFlightLoads: cores * 2,
    decodeConcurrency: cores,
    driverTickInterval: .milliseconds(16),
    residencyPolicy: .frustumFirstThenHalo,   // or .distanceOnly
    alwaysResidentDepth: 2                    // source-native coarse pin
)
let source = try await SwiftPDAL.CopcStreamingPointCloudSource.open(url, options: opts)
source.setBudget(budgetBytes)

let cloud = PointRasteriserPointCloud(
    context: context,
    slotCapacity: slotCapacity,
    pointsPerBatch: source.info.pointsPerBatch,
    label: "PointRasteriserPointCloud.Streaming"
)
rasteriser.addPointCloud(cloud)

let adapter = StreamingAdapter(source: source, cloud: cloud)
adapter.coarsePinnedDepth = 2   // mirror alwaysResidentDepth (telemetry only)
```

**Sizing the pool.** The driver clamps its wanted set by *bytes*, charging each node its
actual point count; the pool allocates *whole batches*. Every small or partial leaf node
still consumes a full slot, so a pool sized 1:1 against the byte budget exhausts before the
source stops admitting. Roughly `2 × (budgetBytes / (pointsPerBatch × bytesPerPoint))` slots
absorbs that granularity waste; cap the total so the per-frame threadgroup count stays
bounded (every slot gets a threadgroup whether resident or not). Watch `starvedTickCount` and
`.settled(.clamped(byPool: true))` to know when you undersized it.

**Coarse pinning** is owned by the source (`StreamingOptions.alwaysResidentDepth`): nodes at
depth ≤ D load coarse-first, never appear in an eviction delta, and are charged against the
byte budget — so a handful of shallow nodes blanket the scene at low density and "black
blocks" become "briefly coarse". The adapter's `coarsePinnedDepth` (default `2`, `-1` = none)
only mirrors it for the `pinnedResidentChunks` telemetry; it drives no residency decision.

### Driving it: `update` vs. `submit` + `pump`

```swift
public func update(camera: Camera, viewport: SIMD2<Float>)  // == submit(camera:viewport:) then pump()
public func submit(camera: Camera, viewport: SIMD2<Float>)
public func submit(cameras: [(camera: Camera, viewport: SIMD2<Float>)])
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

`submit(cameras:)` submits the **union** of several views as one residency target — a
multi-projection frame (CAVE walls plus floor, stereo eyes) or a camera-path look-ahead. A
node is wanted if any view sees it, at the detail the best-placed view needs. Size the budget
to hold the union; `residencyBudgetLimited` reports when it doesn't, and `totalPayloadBytes`
(`totalPoints × bytesPerPoint`) is the natural ceiling for a budget auto-raise — at that
budget every node is wanted, so `residencyBudgetLimited` can no longer be true.

`close()` closes the source (idempotent on the source side) and drops the upload backlog,
clearing `uploadBlockedOnFullPool` and `lastError` with it.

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
public var maxChunkUploadsPerTick: Int = 32
public var maxUploadBytesPerTick: Int = 4 * 1024 * 1024
```

Each `pump()` drains the decoded-chunk backlog until **either** limit is reached, whichever
comes first. `maxUploadBytesPerTick` (4 MB by default) is the one that actually bounds the
render-thread hitch: a chunk's memcpy cost scales with its point count (~17 B/point), so a
chunk *count* says nothing about copy cost. `maxChunkUploadsPerTick` is a secondary cap.
Set either to `Int.max` to defer entirely to the other. **At least one chunk is always
admitted per tick**, so an oversized chunk can never park the backlog.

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
    public var lastError: String?
}
```

The same values are readable individually on the adapter (`residentChunks`, `residentPoints`,
`pinnedResidentChunks`, `pendingUploadCount`, `decodeInFlight`, `decodePendingRequests`,
`decodedPointsPerSecond`, `totalChunksUploaded`, `totalChunksEvicted`,
`totalPendingDroppedByEviction`, `starvedTickCount`, `uploadBlockedOnFullPool`, `lastError`).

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

> **`lastError` and `uploadBlockedOnFullPool` are per-tick signals, not sticky state.** Both
> are cleared at the top of every `pump()` (and by `close()`) and re-established only if the
> condition still holds. Read them as "what happened on the most recent tick" — a one-off
> squeeze can no longer pin a stale string, or a stale `.clamped(byPool: true)` verdict, on a
> per-frame HUD forever. Conversely, do not treat `lastError == nil` as "no error ever
> happened": if you want a persistent record, latch it yourself, or watch the cumulative
> `starvedTickCount`.

`lastError` is a non-fatal notice string, currently one of two: a chunk needing more slots
than the pool's whole capacity (which is skipped), or a transient "slot pool full" (which is
retried on a later tick).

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
    lodLevels: Int = PackedPointCloudFixtures.defaultLODLevels,
    coarseVoxelDivisions: Int = PackedPointCloudFixtures.defaultCoarseVoxelDivisions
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
let packed = PackedPointCloudFixtures.cubeGrid(pointsPerAxis: 24)

let packed = PackedPointCloudFixtures.pack(
    positions: positions,
    colors: colors,
    pointsPerBatch: pointRasteriserThreadsPerGroup * 80,
    lodLevels: PackedPointCloudFixtures.defaultLODLevels,
    coarseVoxelDivisions: PackedPointCloudFixtures.defaultCoarseVoxelDivisions,
    shuffleBatches: true   // Magnopus inter-wave-contention mitigation; false preserves strict Morton order
)
```

`pack(...)` computes bounds → Morton-sorts → assigns a per-point LOD level → buckets each
batch slice level-ascending → quantizes each point to 30 bits relative to its batch's AABB →
(unless disabled) shuffles the batch order. `PackedPointCloudFixtures.decodePosition30Bit(pointIndex:batch:packed:)`
is the CPU-side decode reference for tests.

## Layout constants

```swift
PointRasteriserLayout.rasterBatchStride    == 64
PointRasteriserLayout.rasterFileStride     == 256
PointRasteriserLayout.rasterPixelStride    == 20   // 5 × uint, 4-B aligned
PointRasteriserLayout.visibleBatchStride   == 16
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
  Override the bundle location with `PointRasteriser.pipelinesURL` /
  `RasteriserCapabilities.pipelinesURL` if you vend the resources yourself. A pipeline that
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

These docs describe the **post-0.1.12 working tree** — the tagged 0.1.12 release plus the
in-flight changes on top of it. Relative to 0.1.12 the notable API-visible deltas documented
here are:

- `RasterPixel` lost its `weight` and `padding` fields; `PointRasteriserLayout.rasterPixelStride`
  is now `20` (was `32`), and `count` carries the coverage accumulator.
- `PointRasteriserPointCloud.lodSweepProgress` now reports `1` when idle or complete instead
  of `0` (a zero cursor with front data is no longer indistinguishable from "not started").
- `StreamingAdapter.maxUploadBytesPerTick` (default 4 MB) joins `maxChunkUploadsPerTick` as
  the primary per-tick upload bound.
- `StreamingAdapter.lastError` and `uploadBlockedOnFullPool` are cleared at the top of every
  `pump()` and by `close()` — per-tick signals rather than sticky state.

Earlier in the 0.1.x line, and also documented here rather than in the original 0.1.0 API
notes: `PointRasteriserConfiguration.lodCapacity` was removed in favour of the per-cloud
`lodCapacity` parameter; `enablePointRejection` defaults to `false`; `.screenSpace`
point sizing takes `pointSizeScale` as a literal pixel diameter and ignores the min/max
clamp; and `renderScale`, `pointEdgeAntialiasing`, the in-place `replacePackedPointCloud`
overloads, the slot-pool API, `GPUPacker`, and the `SatinPointRasteriserStreaming` product
were all added.
