// Nearest-point winner pass of the direct path (Apple9+, 64-bit atomics): one
// threadgroup per visible batch, packing (depth << 32) | sourceIndex so one
// atomic max picks the nearest point and, among ties, the largest index. The
// index is the point's pack-order source index, so the resolve reads the
// cloud's source colours and a pick needs no further lookup.
#include "../Common.metal"
#include "../DirectNearest.metal"

// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
struct DirectNearestWinner64Uniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
    int lodDither;
};

#if defined(__HAVE_ATOMIC_ULONG_MIN_MAX__)

kernel void directNearestWinner64Update(
    constant DirectNearestWinner64Uniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const VisibleBatch *visibleBatches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device atomic_ulong *winner [[buffer(ComputeBufferCustom2)]],
    device const uint *stats [[buffer(ComputeBufferCustom3)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom4)]],
    device const uint *xyzLow [[buffer(ComputeBufferCustom5)]],
    device const uint *xyzMed [[buffer(ComputeBufferCustom6)]],
    device const uint *xyzHigh [[buffer(ComputeBufferCustom7)]],
    device const uchar *levels [[buffer(ComputeBufferCustom8)]],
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
                atomic_max_explicit(&winner[pixelIndex], (ulong(depthUint) << 32) | ulong(pointIndex), memory_order_relaxed);
            }
        }
    }
}

#else

// Stub for devices without 64-bit buffer atomics; never dispatched there.
kernel void directNearestWinner64Update(
    constant DirectNearestWinner64Uniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const VisibleBatch *visibleBatches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device ulong *winner [[buffer(ComputeBufferCustom2)]],
    device const uint *stats [[buffer(ComputeBufferCustom3)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom4)]],
    device const uint *xyzLow [[buffer(ComputeBufferCustom5)]],
    device const uint *xyzMed [[buffer(ComputeBufferCustom6)]],
    device const uint *xyzHigh [[buffer(ComputeBufferCustom7)]],
    device const uchar *levels [[buffer(ComputeBufferCustom8)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    (void)uniforms; (void)visibleBatches; (void)files; (void)winner; (void)stats; (void)batches;
    (void)xyzLow; (void)xyzMed; (void)xyzHigh; (void)levels; (void)group; (void)lid;
}

#endif
