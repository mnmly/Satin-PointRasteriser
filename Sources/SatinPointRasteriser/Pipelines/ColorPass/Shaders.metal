// Color pass over the compacted LOD point cloud: one thread per surviving LOD
// point. Re-projects (same transform as the depth pass) and accumulates color.
//
// Three per-point features (looked up in pack order via lodSourceIndices),
// ported from Satin-ComputeRasteriser: displacement (add + NaN cull), tint
// (mix / discard sentinel / translucent-defocus coverage), and motion blur
// (sweep sub-splats along screen-space velocity). Translucent defocus and motion
// blur route through weighted-blended OIT (Σcolor·α, Σα); the plain path is the
// depth-tested integer color sum.
//
// OIT accumulation is depth-tested only in coverage mode, and leniently: a cell
// with no settled depth (covered solely by non-occluding translucent points)
// still accumulates. That keeps opacity occluding — otherwise every surface
// along the ray averages together and the render is an x-ray — while heavily
// defocused points, which skipped the depth write, stay see-through. Pure
// motion-blur accumulation is untested, as before.
//
// PR_SIMD_AGGREGATION reduces the center pixel within the simdgroup only on the
// plain, feature-free path (order-independent integer add → identical buffer).
#include "../Common.metal"
#include "../PointSplat.metal"

// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
//
// `tintOcclusionThreshold` mirrors the depth pass's uniform (a tint alpha at/above
// it stops writing depth). The colour pass does not read it directly — it is here
// so both passes share one uniform name/value — but the depth buffer it produces
// is exactly what the coverage-mode OIT depth test below reads.
struct ColorPassUniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
    float depthTolerance;
    int colorizeChunks;
    int colorizeOverdraw;
    int applyDisplacement;
    int applyTint;
    int tintAlphaIsCoverage;
    float tintOcclusionThreshold;
    float motionBlur;
    int motionBlurSamples;
    float motionBlurMaxSpread;
    int antialiasEdges;
};

kernel void colorPassUpdate(
    constant ColorPassUniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const packed_float3 *lodPositions [[buffer(ComputeBufferCustom0)]],
    device const uint *lodColors [[buffer(ComputeBufferCustom1)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom2)]],
    device RasterPixel *pixels [[buffer(ComputeBufferCustom3)]],
    device const uint *lodStats [[buffer(ComputeBufferCustom4)]],
    device const uint *lodSourceIndices [[buffer(ComputeBufferCustom5)]],
    device const float3 *displacements [[buffer(ComputeBufferCustom6)]],
    device const float4 *tints [[buffer(ComputeBufferCustom7)]],
    device const float3 *prevDisplacements [[buffer(ComputeBufferCustom8)]],
    uint gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]
) {
    const uint count = lodStats[2];
    const bool coverageMode = (uniforms.applyTint != 0 && uniforms.tintAlphaIsCoverage != 0);
    const bool motionBlurOn = uniforms.motionBlur > 0.0;
    const bool anyFeature = (uniforms.applyDisplacement != 0) || (uniforms.applyTint != 0) || motionBlurOn || (uniforms.antialiasEdges != 0);

#if PR_SIMD_AGGREGATION
    if (!anyFeature) {
        // --- Aggregated fast path (plain depth-tested color, no features) ---
        bool valid = gid < count;
        int2 pixelCoord = int2(0);
        int radius = 0;
        float ndcZ = 0.0;
        uint r = 0u, g = 0u, b = 0u;
        if (valid) {
            const float3 point = float3(lodPositions[gid]);
            const RasterFile file = files[0];
            uint depthUint;
            if (projectLODPoint(point, file, uniforms.screenSize, pixelCoord, depthUint, ndcZ)) {
                radius = pointFootprintRadius(point, file, uniforms.viewMatrix, uniforms.projectionMatrix, uniforms.screenSize, uniforms.pointSizeMode, uniforms.minimumPointSize, uniforms.maximumPointSize, uniforms.pointSizeScale);
                uint color = lodColors[gid];
                if (uniforms.colorizeChunks != 0) { color = (lodSourceIndices[gid] >> 13) * 1234567u; }
                else if (uniforms.colorizeOverdraw != 0) { color = 0x00010101u; }
                r = color & 0xffu; g = (color >> 8) & 0xffu; b = (color >> 16) & 0xffu;
            } else { valid = false; }
        }
        const uint SENT = 0xffffffffu;
        uint centerPix = SENT;
        if (valid) {
            const uint ci = uint(pixelCoord.y * uniforms.screenSize.x + pixelCoord.x);
            const uint cd = pixels[ci].depth;
            if (cd != 0u && ndcZ >= uintToDepthReverseZ(cd) * (1.0 - uniforms.depthTolerance)) { centerPix = ci; }
        }
        const uint mr = (centerPix != SENT) ? r : 0u;
        const uint mg = (centerPix != SENT) ? g : 0u;
        const uint mb = (centerPix != SENT) ? b : 0u;
        const uint mc = (centerPix != SENT) ? 1u : 0u;
        uint sr = mr, sg = mg, sb = mb, sc = mc;
        uint leader = simdLane;
        for (uint o = 0u; o < 32u; o++) {
            const uint oPix = simd_shuffle(centerPix, ushort(o));
            if (oPix == centerPix && centerPix != SENT) {
                leader = min(leader, o);
                if (o != simdLane) {
                    sr += simd_shuffle(mr, ushort(o)); sg += simd_shuffle(mg, ushort(o));
                    sb += simd_shuffle(mb, ushort(o)); sc += simd_shuffle(mc, ushort(o));
                }
            }
        }
        if (centerPix != SENT && simdLane == leader) {
            atomic_fetch_add_explicit((device atomic_uint *)&pixels[centerPix].red, sr, memory_order_relaxed);
            atomic_fetch_add_explicit((device atomic_uint *)&pixels[centerPix].green, sg, memory_order_relaxed);
            atomic_fetch_add_explicit((device atomic_uint *)&pixels[centerPix].blue, sb, memory_order_relaxed);
            atomic_fetch_add_explicit((device atomic_uint *)&pixels[centerPix].count, sc, memory_order_relaxed);
        }
        if (valid) {
            for (int oy = -radius; oy <= radius; oy++) {
                const int ty = pixelCoord.y + oy;
                if (ty < 0 || ty >= uniforms.screenSize.y) { continue; }
                const int halfW = pointFootprintHalfWidth(oy, radius);
                const int x0 = max(pixelCoord.x - halfW, 0);
                const int x1 = min(pixelCoord.x + halfW, uniforms.screenSize.x - 1);
                const uint rowBase = uint(ty * uniforms.screenSize.x);
                for (int tx = x0; tx <= x1; tx++) {
                    if (oy == 0 && tx == pixelCoord.x) { continue; } // centre: simd-reduced above
                    const uint pixelIndex = rowBase + uint(tx);
                    const uint cd = pixels[pixelIndex].depth;
                    if (cd == 0u) { continue; }
                    if (ndcZ < uintToDepthReverseZ(cd) * (1.0 - uniforms.depthTolerance)) { continue; }
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].red, r, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].green, g, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].blue, b, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].count, 1u, memory_order_relaxed);
                }
            }
        }
        return;
    }
#endif

    // --- Plain path with per-point features ---
    if (gid >= count) { return; }
    SplatParams params;
    params.screenSize = uniforms.screenSize;
    params.viewMatrix = uniforms.viewMatrix;
    params.projectionMatrix = uniforms.projectionMatrix;
    params.pointSizeMode = uniforms.pointSizeMode;
    params.minimumPointSize = uniforms.minimumPointSize;
    params.maximumPointSize = uniforms.maximumPointSize;
    params.pointSizeScale = uniforms.pointSizeScale;
    params.applyDisplacement = uniforms.applyDisplacement;
    params.applyTint = uniforms.applyTint;
    params.tintAlphaIsCoverage = uniforms.tintAlphaIsCoverage;
    params.tintOcclusionThreshold = uniforms.tintOcclusionThreshold;
    params.depthTolerance = uniforms.depthTolerance;
    params.colorizeChunks = uniforms.colorizeChunks;
    params.colorizeOverdraw = uniforms.colorizeOverdraw;
    params.motionBlur = uniforms.motionBlur;
    params.motionBlurSamples = uniforms.motionBlurSamples;
    params.motionBlurMaxSpread = uniforms.motionBlurMaxSpread;
    params.antialiasEdges = uniforms.antialiasEdges;
    splatColor(params, float3(lodPositions[gid]), lodSourceIndices[gid], lodColors[gid], files[0], pixels, displacements, tints, prevDisplacements);
}
