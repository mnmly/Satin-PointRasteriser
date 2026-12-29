// Nearest-point index pass of the direct path (portable two-pass fallback):
// among the points at each pixel's winning depth, keep the smallest pack-order
// source index.
#include "../Common.metal"
#include "../DirectNearest.metal"

// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
struct DirectNearestIndexUniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
    int lodDither;
};

kernel void directNearestIndexUpdate(
    constant DirectNearestIndexUniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const VisibleBatch *visibleBatches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device const uint *depths [[buffer(ComputeBufferCustom2)]],
    device atomic_uint *indices [[buffer(ComputeBufferCustom3)]],
    device const uint *stats [[buffer(ComputeBufferCustom4)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom5)]],
    device const uint *xyzLow [[buffer(ComputeBufferCustom6)]],
    device const uint *xyzMed [[buffer(ComputeBufferCustom7)]],
    device const uint *xyzHigh [[buffer(ComputeBufferCustom8)]],
    device const uchar *levels [[buffer(ComputeBufferCustom9)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    if (group >= stats[2]) { return; }
    const VisibleBatch visible = visibleBatches[group];
    const RasterBatch batch = batches[visible.batchIndex];
    const RasterFile file = files[batch.fileIndex];

    DirectNearestParams params;
    params.screenSize = uniforms.screenSize;
    params.viewMatrix = uniforms.viewMatrix;
    params.projectionMatrix = uniforms.projectionMatrix;
    params.pointSizeMode = uniforms.pointSizeMode;
    params.minimumPointSize = uniforms.minimumPointSize;
    params.maximumPointSize = uniforms.maximumPointSize;
    params.pointSizeScale = uniforms.pointSizeScale;
    params.lodDither = uniforms.lodDither;

    for (uint localIndex = lid; localIndex < visible.activePoints; localIndex += PR_THREADS_PER_GROUP) {
        const uint pointIndex = batch.firstPoint + localIndex;
        int2 pixelCoord; uint depthUint; int radius;
        if (!directNearestPoint(params, visible, batch, file, pointIndex, xyzLow, xyzMed, xyzHigh, levels, pixelCoord, depthUint, radius)) {
            continue;
        }
        for (int oy = -radius; oy <= radius; oy++) {
            const int ty = pixelCoord.y + oy;
            if (ty < 0 || ty >= uniforms.screenSize.y) { continue; }
            const int halfW = pointFootprintHalfWidth(oy, radius);
            const int x0 = max(pixelCoord.x - halfW, 0);
            const int x1 = min(pixelCoord.x + halfW, uniforms.screenSize.x - 1);
            const uint rowBase = uint(ty * uniforms.screenSize.x);
            for (int tx = x0; tx <= x1; tx++) {
                const uint pixelIndex = rowBase + uint(tx);
                if (depthUint == depths[pixelIndex]) {
                    atomic_fetch_min_explicit(&indices[pixelIndex], pointIndex, memory_order_relaxed);
                }
            }
        }
    }
}
