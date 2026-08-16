import Foundation
import Testing
@testable import SatinPointRasteriser

// Set-equality proof for the row-bounded footprint iteration in `Common.metal`.
//
// The raster passes used to walk the full (2r+1)² bounding square and reject
// each cell with `insidePointFootprint`. They now walk only [−halfW, +halfW] per
// row, where `halfW = pointFootprintHalfWidth(oy, radius)`. The rendered image
// is only unchanged if the two admit **exactly** the same cells, so these tests
// re-implement both predicates in Swift with the same arithmetic MSL uses and
// compare the admitted sets cell-by-cell over the whole radius range the
// rasteriser can produce (`pointFootprintRadius` clamps to 0…16).

/// Mirror of `insidePointFootprint` in `Common.metal`. `float2(offset)` and the
/// dot product are exact for |offset| ≤ 16 (integers ≤ 512 and the quarter
/// integer (r+0.5)² ≤ 272.25 are all exactly representable in `float`), so this
/// is bit-identical to the GPU predicate.
private func mslInsidePointFootprint(ox: Int, oy: Int, radius: Int) -> Bool {
    if radius <= 0 { return ox == 0 && oy == 0 }
    let p = SIMD2<Float>(Float(ox), Float(oy))
    let r = Float(radius) + 0.5
    return (p.x * p.x + p.y * p.y) <= r * r
}

/// Mirror of `pointFootprintHalfWidth` in `Common.metal`.
private func mslFootprintHalfWidth(oy: Int, radius: Int) -> Int {
    let diameter = 2 * radius + 1
    let m = diameter * diameter - 4 * oy * oy
    if m < 0 { return -1 }
    var s = Int(Float(m).squareRoot()) // MSL: int(sqrt(float(m))), truncating
    while (s + 1) * (s + 1) <= m { s += 1 }
    while s > 0 && s * s > m { s -= 1 }
    return s >> 1
}

/// Mirror of `pointFootprintCoverage` in `Common.metal` (edge-AA weight).
private func mslFootprintCoverage(ox: Int, oy: Int, radius: Int) -> Float {
    if radius <= 0 { return (ox == 0 && oy == 0) ? 1 : 0 }
    let d = (Float(ox) * Float(ox) + Float(oy) * Float(oy)).squareRoot()
    let r = Float(radius) + 0.5
    return min(max(r - d, 0), 1)
}

/// The row-bounded cell set is **identical** to the per-cell-predicate set for
/// every radius the rasteriser can emit, over the whole bounding square (and a
/// one-cell margin outside it, to catch a half-width that over-reaches).
@Test func rowBoundedFootprintMatchesPerCellPredicate() {
    for radius in 0 ... 16 {
        for oy in -(radius + 1) ... (radius + 1) {
            let halfW = mslFootprintHalfWidth(oy: oy, radius: radius)
            for ox in -(radius + 1) ... (radius + 1) {
                let byPredicate = mslInsidePointFootprint(ox: ox, oy: oy, radius: radius)
                // The row loop never runs for |oy| > radius, so those rows admit
                // nothing regardless of what the half-width would say.
                let byRowBounds = abs(oy) <= radius && halfW >= 0 && abs(ox) <= halfW
                #expect(byPredicate == byRowBounds, "radius=\(radius) offset=(\(ox), \(oy)) halfW=\(halfW)")
            }
        }
    }
}

/// The float `sqrt` seed is already exact — the two correction loops in
/// `pointFootprintHalfWidth` never fire. (m ≡ 1 mod 4 is never a perfect square
/// adjacent to the rounding error of a `float` sqrt at these magnitudes.) Pinned
/// so a future radius cap increase that breaks the assumption is caught here
/// rather than as a one-pixel image diff.
@Test func footprintHalfWidthSqrtSeedIsExact() {
    for radius in 0 ... 16 {
        for oy in -radius ... radius {
            let m = (2 * radius + 1) * (2 * radius + 1) - 4 * oy * oy
            let seed = Int(Float(m).squareRoot())
            #expect(seed * seed <= m && (seed + 1) * (seed + 1) > m, "radius=\(radius) oy=\(oy) m=\(m)")
        }
    }
}

/// Edge antialiasing keeps its per-cell distance math, so the row bounds must
/// not clip any cell with non-zero coverage — and every cell they do admit must
/// have non-zero coverage (a zero-weight atomic would still be a wasted write).
@Test func rowBoundedFootprintMatchesNonZeroCoverage() {
    for radius in 0 ... 16 {
        for oy in -radius ... radius {
            let halfW = mslFootprintHalfWidth(oy: oy, radius: radius)
            for ox in -(radius + 1) ... (radius + 1) {
                let covered = mslFootprintCoverage(ox: ox, oy: oy, radius: radius) > 0
                #expect(covered == (halfW >= 0 && abs(ox) <= halfW), "radius=\(radius) offset=(\(ox), \(oy))")
            }
        }
    }
}
