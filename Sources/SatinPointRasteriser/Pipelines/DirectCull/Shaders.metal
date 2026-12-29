// Front end of the direct path: one thread per source batch. Frustum-cull the
// batch, pick its decode precision and CLOD threshold exactly as LODSelect
// does, and append the survivors to a list of visible batches. The direct
// depth and colour passes then draw those batches straight from the source
// buffers, one threadgroup each — no per-point copy, so nothing to keep in
// step with the camera and no second set of point buffers.
#include "../Common.metal"

// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
struct DirectCullUniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int enableFrustumCulling;
    int lodBias;
    int enableCLOD;
};

kernel void directCullUpdate(
    constant DirectCullUniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device VisibleBatch *visibleBatches [[buffer(ComputeBufferCustom2)]],
    // stats[0] = visible batch count, stats[2] = the count the finalize pass
    // publishes, stats[3] = sum of activePoints (points the passes iterate).
    device atomic_uint *stats [[buffer(ComputeBufferCustom3)]],
    constant uint &batchCount [[buffer(ComputeBufferCustom4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= batchCount) {
        return;
    }
    const RasterBatch batch = batches[gid];
    if (batch.state == 0) {
        return;
    }
    const RasterFile file = files[batch.fileIndex];

    if (uniforms.enableFrustumCulling != 0) {
        if (!intersectsFrustum(file.transformFrustum, batchMin(batch), batchMax(batch))) {
            return;
        }
    }

    const float pixelSize = pixelSizeOnScreen(batch, file, uniforms.viewMatrix, uniforms.projectionMatrix, uniforms.screenSize);
    int level;
    if (pixelSize < 100.0) level = 4;
    else if (pixelSize < 200.0) level = 3;
    else if (pixelSize < 500.0) level = 2;
    else if (pixelSize < 10000.0) level = 1;
    else level = 0;

    // CLOD off: sentinel that's always ≥ dither(1.0) + pointLevel(7) + 0.5, so
    // the per-point keep-test never culls.
    const float lodThreshold = (uniforms.enableCLOD != 0)
        ? max(0.0, lodThresholdFromPixelSize(pixelSize, uniforms.lodBias))
        : 99.0;

    // Survivor prefix; see LODSelect.
    uint activePoints = batch.numPoints;
    if (batch.lodCum67 != 0u) {
        const int lmax = clamp(int(floor(lodThreshold + 0.5)), 0, 7);
        const uint words[4] = { batch.lodCum01, batch.lodCum23, batch.lodCum45, batch.lodCum67 };
        const uint word = words[lmax >> 1];
        activePoints = ((lmax & 1) != 0) ? (word >> 16) : (word & 0xffffu);
    }
    if (activePoints == 0u) {
        return;
    }

    const uint dst = atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    VisibleBatch visible;
    visible.batchIndex = gid;
    visible.activePoints = activePoints;
    visible.level = level;
    visible.lodThreshold = lodThreshold;
    visibleBatches[dst] = visible;
    atomic_fetch_add_explicit(&stats[3], activePoints, memory_order_relaxed);
}
