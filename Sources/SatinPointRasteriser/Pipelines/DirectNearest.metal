// The per-point front half of the direct path's nearest-mode kernels: the CLOD
// keep-test, the decode from the source buffers, the projection and the splat
// radius. Mirrors what DirectDepth does before it splats, minus displacement
// and tint, which nearest mode ignores on both routes.
//
// Include after Common.metal.

struct DirectNearestParams {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
    int lodDither;
};

// False when the point is thinned away, off-screen, or at the depth the
// buffers use as their "empty" value.
inline bool directNearestPoint(
    DirectNearestParams params,
    VisibleBatch visible,
    RasterBatch batch,
    RasterFile file,
    uint pointIndex,
    device const uint *xyzLow,
    device const uint *xyzMed,
    device const uint *xyzHigh,
    device const uchar *levels,
    thread int2 &pixelCoord,
    thread uint &depthUint,
    thread int &radius
) {
    const float pointLevel = float(uint(levels[pointIndex]) & 0x7u);
    const float dither = (params.lodDither != 0) ? hashUnit(pointIndex) : 0.5;
    if (dither >= visible.lodThreshold - pointLevel + 0.5) { return false; }

    const float3 point = decodePoint(pointIndex, batch, xyzLow, xyzMed, xyzHigh, visible.level);
    float ndcZ;
    if (!projectLODPoint(point, file, params.screenSize, pixelCoord, depthUint, ndcZ)) { return false; }
    if (depthUint == 0u) { return false; }
    radius = pointFootprintRadius(
        point, file, params.viewMatrix, params.projectionMatrix, params.screenSize,
        params.pointSizeMode, params.minimumPointSize, params.maximumPointSize, params.pointSizeScale
    );
    return true;
}
