// Depth pass of the direct path: one threadgroup per visible batch (see
// DirectCull). Each thread walks its share of the batch, applies the CLOD
// keep-test, decodes the point from the source buffers and hands it to the
// same per-point code the LOD-set depth pass uses.
#include "../Common.metal"
#include "../PointSplat.metal"

// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
struct DirectDepthUniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
    int applyDisplacement;
    int applyTint;
    int tintAlphaIsCoverage;
    float tintOcclusionThreshold;
    int lodDither;
};

kernel void directDepthUpdate(
    constant DirectDepthUniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const VisibleBatch *visibleBatches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device RasterPixel *pixels [[buffer(ComputeBufferCustom2)]],
    device const uint *stats [[buffer(ComputeBufferCustom3)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom4)]],
    device const float3 *displacements [[buffer(ComputeBufferCustom5)]],
    device const float4 *tints [[buffer(ComputeBufferCustom6)]],
    device const uint *xyzLow [[buffer(ComputeBufferCustom7)]],
    device const uint *xyzMed [[buffer(ComputeBufferCustom8)]],
    device const uint *xyzHigh [[buffer(ComputeBufferCustom9)]],
    device const uchar *levels [[buffer(ComputeBufferCustom10)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    // On hardware without indirect dispatch every batch slot gets a threadgroup.
    if (group >= stats[2]) {
        return;
    }
    const VisibleBatch visible = visibleBatches[group];
    const RasterBatch batch = batches[visible.batchIndex];
    const RasterFile file = files[batch.fileIndex];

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

    for (uint localIndex = lid; localIndex < visible.activePoints; localIndex += PR_THREADS_PER_GROUP) {
        const uint pointIndex = batch.firstPoint + localIndex;
        const float pointLevel = float(uint(levels[pointIndex]) & 0x7u);
        const float dither = (uniforms.lodDither != 0) ? hashUnit(pointIndex) : 0.5;
        if (dither >= visible.lodThreshold - pointLevel + 0.5) {
            continue;
        }
        const float3 point = decodePoint(pointIndex, batch, xyzLow, xyzMed, xyzHigh, visible.level);
        splatDepth(params, point, pointIndex, file, pixels, displacements, tints);
    }
}
