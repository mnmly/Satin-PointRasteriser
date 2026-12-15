#if os(macOS)
import Foundation
import Metal
import Satin
import SatinPointRasteriser
import simd

// Offscreen GPU benchmark for the Slice-4 fast paths. Renders a ≥10M-point
// fixture under two cameras (a framed view and a Magnopus "View 5" worst-case
// where the whole cloud collapses into a tiny, high-overdraw screen region) for
// each pipeline variant, timing with MTLCommandBuffer gpuStart/EndTime.

guard let device = MTLCreateSystemDefaultDevice() else {
    print("No Metal device."); exit(1)
}

// --- Environment overrides -------------------------------------------------
// Every knob defaults to the historical hard-coded value, so a bare
// `PointRasteriserBench` invocation measures exactly what it always has.
//
//   PR_BENCH_POINT_SIZE_SCALE  comma-separated sweep, default "1"
//                              (shipping default is 5)
//   PR_BENCH_MIN_POINT_SIZE    world mode only; default 1
//   PR_BENCH_MAX_POINT_SIZE    world mode only; default = the cell's
//                              pointSizeScale (so scale=1 → max=1 as before,
//                              scale=5 → the shipping default max)
//   PR_BENCH_POINT_SIZE_MODE   "screen" | "world", default "screen". In screen
//                              mode PR_BENCH_POINT_SIZE_SCALE is the on-screen
//                              px diameter and the min/max band is ignored (see
//                              PointSizing); in world mode it is a scene-unit
//                              sphere radius clamped to that band.
//   PR_BENCH_RENDER_SCALE      comma-separated sweep, default "1"
//   PR_BENCH_POINTS_PER_AXIS   fixture size, default 216 (≈10.08M points)
//   PR_BENCH_WIDTH / _HEIGHT   default 1024
//   PR_BENCH_WARMUP / _FRAMES  default 3 / 12
//   PR_BENCH_VARIANTS          comma-separated exact variant names to run
//   PR_BENCH_CAMERAS           comma-separated camera names to run
//   PR_BENCH_MODES             "select,skip" (default both)
//   PR_BENCH_STAT              "mean" (default), "median", "min", or "pNN"
//   PR_BENCH_REPEATS           repeat the whole matrix N times, default 1
//   PR_BENCH_TRACE=1           print every timed per-frame GPU ms
//   PR_BENCH_ENCODES_PER_CB    encode N identical frames into one command
//                              buffer and report cbTime/N, default 1. Values
//                              >1 keep the GPU saturated so its clocks stay in
//                              a steady state — per-frame commit+wait leaves
//                              the GPU idle between frames and the resulting
//                              DVFS oscillation swamps small kernel deltas.
//                              Only valid with MODES=skip (a jittered camera
//                              would race the single-slot uniform buffer).
//   PR_BENCH_PASS_TIMINGS=1    enable PointRasteriser.isPassTimingEnabled and
//                              print a per-pass GPU-ms breakdown table under
//                              each cell's variant table (median over the timed
//                              frames, plus each pass's share of the summed
//                              pass time). Adds MTLCounterSampleBuffer stage-
//                              boundary attachments to every internal encoder;
//                              the whole-frame cbTime column stays comparable
//                              but is not bit-identical to an untimed run.
//   PR_BENCH_OVERDRAW_DISTANCE camera Z for the "Overdraw" view, default 40.
//                              Large values collapse the whole cloud onto a
//                              handful of pixels — the degenerate case the SIMD
//                              aggregation fast path is designed for.
//   PR_BENCH_AB=1              interleave the selected variants frame-by-frame
//                              on live rasterisers (order rotated per frame)
//                              instead of running each variant to completion in
//                              turn. Pairs the variants against the same
//                              external GPU load (WindowServer, other apps),
//                              which otherwise dominates run-to-run deltas.

func envString(_ key: String) -> String? {
    guard let raw = ProcessInfo.processInfo.environment[key] else { return nil }
    let trimmed = raw.trimmingCharacters(in: .whitespaces)
    return trimmed.isEmpty ? nil : trimmed
}

func envList(_ key: String) -> [String]? {
    envString(key)?.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
}

func envInt(_ key: String, _ fallback: Int) -> Int {
    guard let s = envString(key), let v = Int(s) else { return fallback }
    return v
}

func envFloat(_ key: String, _ fallback: Float?) -> Float? {
    guard let s = envString(key), let v = Float(s) else { return fallback }
    return v
}

func envFloatList(_ key: String, _ fallback: [Float]) -> [Float] {
    guard let items = envList(key) else { return fallback }
    let parsed = items.compactMap { Float($0) }
    return parsed.isEmpty ? fallback : parsed
}

let renderWidth = envInt("PR_BENCH_WIDTH", 1024)
let renderHeight = envInt("PR_BENCH_HEIGHT", 1024)
let warmupFrames = envInt("PR_BENCH_WARMUP", 3)
let timedFrames = envInt("PR_BENCH_FRAMES", 12)
let pointsPerAxis = envInt("PR_BENCH_POINTS_PER_AXIS", 216)
let pointSizeScales = envFloatList("PR_BENCH_POINT_SIZE_SCALE", [1])
let renderScales = envFloatList("PR_BENCH_RENDER_SCALE", [1])
let minimumPointSizeOverride = envFloat("PR_BENCH_MIN_POINT_SIZE", nil)
let maximumPointSizeOverride = envFloat("PR_BENCH_MAX_POINT_SIZE", nil)
let pointSizeModeName = (envString("PR_BENCH_POINT_SIZE_MODE") ?? "screen").lowercased()
let usesWorldSpacePointSize = pointSizeModeName.hasPrefix("world")
let variantFilter = envList("PR_BENCH_VARIANTS")
let cameraFilter = envList("PR_BENCH_CAMERAS")
let modeFilter = envList("PR_BENCH_MODES") ?? ["select", "skip"]
// "mean" (default), "median", "min", or "pNN" (e.g. "p10") — `min`/`pNN` reject
// the GPU clock-ramp / contention tail that dominates whole-command-buffer noise.
let statName = (envString("PR_BENCH_STAT") ?? "mean").lowercased()
let matrixRepeats = max(1, envInt("PR_BENCH_REPEATS", 1))
let traceFrames = envString("PR_BENCH_TRACE") == "1"
let encodesPerCB = max(1, envInt("PR_BENCH_ENCODES_PER_CB", 1))
let abInterleave = envString("PR_BENCH_AB") == "1"
let overdrawDistance = envFloat("PR_BENCH_OVERDRAW_DISTANCE", 40) ?? 40
let reportPassTimings = envString("PR_BENCH_PASS_TIMINGS") == "1"

let caps = RasteriserCapabilities(device: device)
print("Device: \(caps.gpuFamilyDescription), supportsApple9=\(caps.supportsApple9), use64BitAtomics=\(caps.use64BitAtomics)")

// ~10.1M points (216³ by default). Shuffle disabled for a deterministic build.
print("Building fixture (\(pointsPerAxis)³ ≈ \(String(format: "%.2f", pow(Double(pointsPerAxis), 3) / 1e6))M points)…")
let buildStart = Date()
let packed = PointCloudFixtures.cubeGrid(pointsPerAxis: pointsPerAxis)
print("  built \(packed.pointCount) points in \(String(format: "%.1f", Date().timeIntervalSince(buildStart)))s")

struct CameraSetup { let name: String; let apply: (PerspectiveCamera) -> Void }
let cameras: [CameraSetup] = [
    CameraSetup(name: "Framed") { c in c.position = [1.5, 1.2, 2.2]; c.lookAt(target: .zero) },
    // View 5: camera far back so the cloud projects into a tiny, extreme-overdraw region.
    CameraSetup(name: "Overdraw") { c in c.position = [0, 0, overdrawDistance]; c.lookAt(target: .zero) },
]

struct Variant {
    let name: String
    let use64: Bool?
    let configure: (inout PointRasteriserConfiguration) -> Void
}

// All variants disable CLOD so the full 10M-point workload rasterizes every
// frame (a fair, worst-case comparison; CLOD would cull the Overdraw view to a
// handful of coarse points and hide the contention the fast paths target).
let variants: [Variant] = [
    Variant(name: "HQ avg", use64: nil) { c in
        c.renderMode = .highQualityAverage; c.enableSimdAggregation = false; c.enablePointRejection = false
    },
    Variant(name: "HQ avg +simd", use64: nil) { c in
        c.renderMode = .highQualityAverage; c.enableSimdAggregation = true; c.enablePointRejection = false
    },
    Variant(name: "HQ avg +simd +reject", use64: nil) { c in
        c.renderMode = .highQualityAverage; c.enableSimdAggregation = true; c.enablePointRejection = true
    },
    Variant(name: "Nearest 64-bit", use64: true) { c in
        c.renderMode = .nearestPoint; c.enablePointRejection = false
    },
    Variant(name: "Nearest fallback", use64: false) { c in
        c.renderMode = .nearestPoint; c.enablePointRejection = false
    },
]

func percentile(_ values: [Double], _ p: Double) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    let rank = p * Double(sorted.count - 1)
    let lo = Int(rank.rounded(.down)), hi = Int(rank.rounded(.up))
    let frac = rank - Double(lo)
    return sorted[lo] * (1 - frac) + sorted[hi] * frac
}

/// Render `warmup + timed` frames; return the timed per-frame GPU ms.
// `forceReselect`: jitter the camera by an imperceptible epsilon each frame so
// the full-sweep LODSelect skip key never matches → LODSelect runs every frame
// (the pre-skip behavior). The rendered workload is otherwise identical, so the
// static ("skip") vs jittered ("select") delta isolates the LODSelect cost.
struct Cell {
    let pointSizeScale: Float
    let renderScale: Float
    var minimumPointSize: Float { minimumPointSizeOverride ?? 1 }
    var maximumPointSize: Float { maximumPointSizeOverride ?? pointSizeScale }
    /// The cell's sizing as the rasteriser's single point-size knob. Screen mode
    /// has no pixel band by construction, so the min/max overrides only reach the
    /// world-space case.
    var pointSizing: PointSizing {
        usesWorldSpacePointSize
            ? .worldSpace(radius: pointSizeScale, minimumPixels: minimumPointSize, maximumPixels: maximumPointSize)
            : .screenSpace(pixels: pointSizeScale)
    }
    var label: String {
        usesWorldSpacePointSize
            ? String(format: "pointSizeRadius=%g min=%g max=%g mode=world renderScale=%g",
                     pointSizeScale, minimumPointSize, maximumPointSize, renderScale)
            : String(format: "pointSizePixels=%g mode=screen renderScale=%g", pointSizeScale, renderScale)
    }
}

/// One fully configured, live rasteriser + cloud + camera for a single
/// (variant, camera, cell) combination, so several can be held at once and
/// driven frame-by-frame in an interleaved A/B.
struct Rig {
    let name: String
    let context: Context
    let rasteriser: PointRasteriser
    let camera: PerspectiveCamera
    let basePosition: SIMD3<Float>
    let viewport: simd_float4
}

func makeRig(variant: Variant, camera cameraSetup: CameraSetup, cell: Cell) -> Rig {
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm, depthPixelFormat: .depth32Float)
    let rasteriser = PointRasteriser(context: context, use64BitAtomics: variant.use64)
    rasteriser.setup()
    var config = PointRasteriserConfiguration()
    config.enableCLOD = false
    config.pointSizing = cell.pointSizing
    config.holeFillIterations = 0
    variant.configure(&config)
    rasteriser.configuration = config
    rasteriser.isPassTimingEnabled = reportPassTimings

    let cloud = PointRasteriserPointCloud(context: context, packed: packed)
    rasteriser.addPointCloud(cloud)
    rasteriser.renderScale = cell.renderScale
    rasteriser.resize(size: (Float(renderWidth), Float(renderHeight)), scaleFactor: 1)

    let camera = PerspectiveCamera(context: context, position: [0, 0, 2.4], near: 0.01, far: 200, fov: 45)
    camera.aspect = Float(renderWidth) / Float(renderHeight)
    cameraSetup.apply(camera)
    return Rig(name: variant.name, context: context, rasteriser: rasteriser, camera: camera,
               basePosition: camera.position,
               viewport: simd_float4(0, 0, Float(renderWidth), Float(renderHeight)))
}

// --- Per-pass GPU timing collection ---------------------------------------
// `PR_BENCH_PASS_TIMINGS=1` only. Frames are collected per
// "variant | camera | mode" key for the cell currently being measured and
// flushed as a table once the cell's variant table has printed.
var passTimingFrames: [String: [[PassTimings]]] = [:]
var passTimingOrder: [String] = []
var currentPassTimingKey: String?

@MainActor
func recordPassTimings(_ rig: Rig) {
    guard reportPassTimings, let key = currentPassTimingKey else { return }
    let timings = rig.rasteriser.lastPassTimings
    guard !timings.isEmpty else { return }
    if passTimingFrames[key] == nil { passTimingOrder.append(key) }
    passTimingFrames[key, default: []].append(timings)
}

/// Render one frame on `rig`; returns its GPU ms (already divided by `encodesPerCB`).
@MainActor
func step(_ rig: Rig, frame: Int, forceReselect: Bool) -> Double? {
    if forceReselect {
        rig.camera.position = rig.basePosition + SIMD3<Float>(Float(frame) * 1e-5, 0, 0)
        rig.camera.lookAt(target: .zero)
    }
    guard let cb = rig.context.commandQueue.makeCommandBuffer() else { return nil }
    rig.rasteriser.update(renderContext: rig.context, camera: rig.camera, viewport: rig.viewport, index: 0)
    for _ in 0 ..< encodesPerCB {
        do { try rig.rasteriser.encode(cb) } catch { fatalError("rasteriser encode failed: \(error)") }
    }
    cb.commit()
    // Metal runs the completion handlers before this returns, so the pass
    // timings for *this* command buffer are already published.
    cb.waitUntilCompleted()
    if frame >= warmupFrames { recordPassTimings(rig) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 / Double(encodesPerCB)
}

func trace(_ name: String, _ cam: CameraSetup, _ forceReselect: Bool, _ times: [Double]) {
    guard traceFrames else { return }
    let list = times.map { String(format: "%.2f", $0) }.joined(separator: " ")
    print("// trace \(name) / \(cam.name) / \(forceReselect ? "select" : "skip"): \(list)")
}

// Each rig owns a ~1.4 GB point cloud + raster buffers. Without an explicit
// pool the autoreleased Metal objects pile up across a multi-cell run until the
// machine swaps, which inflates and destabilises every later timing.
@MainActor
func benchmark(variant: Variant, camera cameraSetup: CameraSetup, cell: Cell, forceReselect: Bool) -> [Double] {
    var times: [Double] = []
    autoreleasepool {
        let rig = makeRig(variant: variant, camera: cameraSetup, cell: cell)
        for frame in 0 ..< (warmupFrames + timedFrames) {
            autoreleasepool {
                guard let ms = step(rig, frame: frame, forceReselect: forceReselect) else { return }
                if frame >= warmupFrames { times.append(ms) }
            }
        }
    }
    trace(variant.name, cameraSetup, forceReselect, times)
    return times
}

/// Drive every variant frame-by-frame on live rigs, rotating the order each
/// frame, so all variants sample the same external GPU load.
@MainActor
func benchmarkInterleaved(_ vars: [Variant], camera cameraSetup: CameraSetup, cell: Cell, forceReselect: Bool) -> [String: [Double]] {
    var times: [String: [Double]] = [:]
    let mode = forceReselect ? "select" : "skip"
    autoreleasepool {
        let rigs = vars.map { makeRig(variant: $0, camera: cameraSetup, cell: cell) }
        for frame in 0 ..< (warmupFrames + timedFrames) {
            for slot in 0 ..< rigs.count {
                autoreleasepool {
                    let rig = rigs[(slot + frame) % rigs.count]
                    currentPassTimingKey = "\(rig.name) | \(cameraSetup.name) | \(mode)"
                    guard let ms = step(rig, frame: frame, forceReselect: forceReselect) else { return }
                    if frame >= warmupFrames { times[rig.name, default: []].append(ms) }
                }
            }
        }
    }
    for v in vars { trace(v.name, cameraSetup, forceReselect, times[v.name] ?? []) }
    return times
}

func summarize(_ t: [Double]) -> Double {
    guard !t.isEmpty else { return 0 }
    switch statName {
    case "median": return percentile(t, 0.5)
    case "min": return percentile(t, 0)
    case let s where s.hasPrefix("p"): return percentile(t, (Double(s.dropFirst()) ?? 50) / 100)
    default: return t.reduce(0, +) / Double(t.count)
    }
}

var interleavedCache: [String: [String: [Double]]] = [:]
var passIndex = 0

@MainActor
func statMs(_ variant: Variant, _ cam: CameraSetup, _ cell: Cell, forceReselect: Bool) -> Double {
    if abInterleave {
        let key = "\(passIndex)|\(cell.label)|\(cam.name)|\(forceReselect)"
        if interleavedCache[key] == nil {
            interleavedCache[key] = benchmarkInterleaved(runnableVariants, camera: cam, cell: cell, forceReselect: forceReselect)
        }
        return summarize(interleavedCache[key]?[variant.name] ?? [])
    }
    currentPassTimingKey = "\(variant.name) | \(cam.name) | \(forceReselect ? "select" : "skip")"
    defer { currentPassTimingKey = nil }
    return summarize(benchmark(variant: variant, camera: cam, cell: cell, forceReselect: forceReselect))
}

/// Print the per-pass GPU-ms breakdown collected for the cell just measured,
/// then clear it. Passes are keyed by label plus their occurrence index within
/// a frame, so hole-fill iterations (same label, several encoders) stay
/// distinct rows.
@MainActor
func flushPassTimings() {
    guard reportPassTimings, !passTimingOrder.isEmpty else { return }
    for key in passTimingOrder {
        guard let frames = passTimingFrames[key], !frames.isEmpty else { continue }
        var order: [String] = []
        var samples: [String: [Double]] = [:]
        for frame in frames {
            var seen: [String: Int] = [:]
            for pass in frame {
                let n = seen[pass.label, default: 0]
                seen[pass.label] = n + 1
                let row = n == 0 ? pass.label : "\(pass.label)#\(n + 1)"
                if samples[row] == nil { order.append(row) }
                samples[row, default: []].append(pass.gpuMilliseconds)
            }
        }
        let medians = order.map { (name: $0, ms: percentile(samples[$0] ?? [], 0.5)) }
        let total = medians.reduce(0) { $0 + $1.ms }
        print("### pass timings — \(key)  (median of \(frames.count) frames, Σ \(String(format: "%.3f", total)) ms)\n")
        print("| Pass | ms | % |")
        print("|---|---|---|")
        for entry in medians {
            let pct = total > 0 ? entry.ms / total * 100 : 0
            print(String(format: "| %@ | %.3f | %.1f%% |", entry.name, entry.ms, pct))
        }
        print("")
    }
    passTimingFrames.removeAll()
    passTimingOrder.removeAll()
}

// A filter list also *orders* the run (so an A/B can be repeated in both
// orders to cancel GPU clock-ramp bias); an absent filter keeps declaration order.
let activeVariants: [Variant] = variantFilter.map { names in
    names.compactMap { name in variants.first { $0.name == name } }
} ?? variants
let activeCameras: [CameraSetup] = cameraFilter.map { names in
    names.compactMap { name in cameras.first { $0.name == name } }
} ?? cameras
// Variants the device can actually run (the interleaved A/B builds a live
// rig per entry, so unsupported ones must be dropped up front).
let runnableVariants = activeVariants.filter { !($0.use64 == true && !caps.supportsApple9) }
let runSelect = modeFilter.contains("select")
let runSkip = modeFilter.contains("skip")

for repeatIndex in 0 ..< matrixRepeats {
    passIndex = repeatIndex
    for renderScale in renderScales {
        for pointSizeScale in pointSizeScales {
            let cell = Cell(pointSizeScale: pointSizeScale, renderScale: renderScale)
            // Header. Each camera reports two columns: "select" (LODSelect every
            // frame, the pre-skip behavior) and "skip" (static-scene, LODSelect
            // reused) — mean (or median) ms.
            var title = "\n## PointRasteriser benchmark — \(caps.gpuFamilyDescription), \(renderWidth)×\(renderHeight)"
            title += ", \(packed.pointCount) pts, \(timedFrames) timed frames"
            title += ", \(cell.label), \(statName)"
            if matrixRepeats > 1 { title += ", pass \(repeatIndex + 1)/\(matrixRepeats)" }
            print(title + "\n")
            var header = "| Variant |"
            var sep = "|---|"
            for cam in activeCameras {
                header += " \(cam.name): "
                if runSelect && runSkip { header += "select → skip ms |" }
                else { header += (runSelect ? "select ms |" : "skip ms |") }
                sep += "---|"
            }
            print(header)
            print(sep)

            for variant in activeVariants {
                if variant.use64 == true, !caps.supportsApple9 {
                    var row = "| \(variant.name) |"
                    for _ in activeCameras { row += " n/a |" }
                    print(row)
                    continue
                }
                var row = "| \(variant.name) |"
                for cam in activeCameras {
                    let sel = runSelect ? statMs(variant, cam, cell, forceReselect: true) : 0
                    let skip = runSkip ? statMs(variant, cam, cell, forceReselect: false) : 0
                    if runSelect && runSkip {
                        let pct = sel > 0 ? (sel - skip) / sel * 100 : 0
                        row += String(format: " %.2f → %.2f (−%.0f%%) |", sel, skip, pct)
                    } else {
                        row += String(format: " %.2f |", runSelect ? sel : skip)
                    }
                }
                print(row)
            }
            print("")
            flushPassTimings()
        }
    }
}
#else
print("PointRasteriserBench is only available on macOS.")
#endif
