// The per-point half of the depth and colour passes: everything that happens
// once a point's object-space position and pack-order index are known. Shared
// by the passes over the compacted LOD set (DepthPass, ColorPass) and the
// passes that decode straight from the source batches (DirectDepth,
// DirectColor), so the two routes cannot drift apart.
//
// Include after Common.metal.

struct SplatParams {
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
    float depthTolerance;
    int colorizeChunks;
    int colorizeOverdraw;
    float motionBlur;
    int motionBlurSamples;
    float motionBlurMaxSpread;
    int antialiasEdges;
};

// Depth: optionally displace, project, splat the footprint and atomic-max the
// reverse-Z depth. `point` is the undisplaced object-space position.
inline void splatDepth(
    SplatParams params,
    float3 point,
    uint pointIndex,
    RasterFile file,
    device RasterPixel *pixels,
    device const float3 *displacements,
    device const float4 *tints
) {
    const bool coverageMode = (params.applyTint != 0 && params.tintAlphaIsCoverage != 0);
    if (params.applyDisplacement != 0) {
        point += displacements[pointIndex];
        if (any(isnan(point))) { return; } // NaN displacement = drop the point
    }
    // The discard sentinel (a < 0) drops the point in EVERY tint mode, matching
    // the colour pass — a discarded point must never occlude. (Before this was
    // hoisted out of the coverage branch, sentinel points under a mix-mode tint
    // wrote depth but painted nothing: invisible occluders punching holes
    // through whatever was behind them.)
    //
    // Translucent defocus (coverage mode only): a point writes depth only while
    // it is opaque enough to occlude — nothing at/above the occlusion threshold
    // does. Everything else settles the nearest-surface depth the colour pass
    // tests OIT against, so opaque points still hide what is behind them.
    if (params.applyTint != 0) {
        const float tintAlpha = tints[pointIndex].a;
        if (tintAlpha < 0.0) { return; }
        if (coverageMode && tintAlpha >= params.tintOcclusionThreshold) { return; }
    }

    int2 pixelCoord; uint depth; float ndcZ;
    if (!projectLODPoint(point, file, params.screenSize, pixelCoord, depth, ndcZ)) { return; }

    const int radius = pointFootprintRadius(point, file, params.viewMatrix, params.projectionMatrix, params.screenSize, params.pointSizeMode, params.minimumPointSize, params.maximumPointSize, params.pointSizeScale);
    for (int oy = -radius; oy <= radius; oy++) {
        const int ty = pixelCoord.y + oy;
        if (ty < 0 || ty >= params.screenSize.y) { continue; }
        const int halfW = pointFootprintHalfWidth(oy, radius);
        const int x0 = max(pixelCoord.x - halfW, 0);
        const int x1 = min(pixelCoord.x + halfW, params.screenSize.x - 1);
        const uint rowBase = uint(ty * params.screenSize.x);
        for (int tx = x0; tx <= x1; tx++) {
            atomic_fetch_max_explicit((device atomic_uint *)&pixels[rowBase + uint(tx)].depth, depth, memory_order_relaxed);
        }
    }
}

// Colour: re-project exactly as the depth pass did and accumulate colour into
// every footprint cell that passes the depth test. `base` is the undisplaced
// object-space position, `sourceColor` the point's packed RGBA8.
inline void splatColor(
    SplatParams params,
    float3 base,
    uint pointIndex,
    uint sourceColor,
    RasterFile file,
    device RasterPixel *pixels,
    device const float3 *displacements,
    device const float4 *tints,
    device const float3 *prevDisplacements
) {
    const bool coverageMode = (params.applyTint != 0 && params.tintAlphaIsCoverage != 0);
    const bool motionBlurOn = params.motionBlur > 0.0;
    float3 point = base;
    if (params.applyDisplacement != 0) {
        point += displacements[pointIndex];
        if (any(isnan(point))) { return; }
    }

    int2 pixelCoord; uint depthUint; float ndcZ;
    if (!projectLODPoint(point, file, params.screenSize, pixelCoord, depthUint, ndcZ)) { return; }

    uint color = sourceColor;
    if (params.colorizeChunks != 0) { color = (pointIndex >> 13) * 1234567u; }
    else if (params.colorizeOverdraw != 0) { color = 0x00010101u; }
    uint r = color & 0xffu;
    uint g = (color >> 8) & 0xffu;
    uint b = (color >> 16) & 0xffu;

    const bool oit = coverageMode || motionBlurOn;
    float coverage = 1.0;
    if (params.applyTint != 0) {
        const float4 tint = tints[pointIndex];
        if (tint.a < 0.0) { return; } // discard sentinel
        if (coverageMode) {
            coverage = saturate(1.0 - tint.a);
        } else {
            const float w = saturate(tint.a);
            const float3 orig = float3(float(r), float(g), float(b)) * (1.0 / 255.0);
            const float3 mixed = mix(orig, saturate(tint.rgb), w);
            r = uint(saturate(mixed.x) * 255.0 + 0.5);
            g = uint(saturate(mixed.y) * 255.0 + 0.5);
            b = uint(saturate(mixed.z) * 255.0 + 0.5);
        }
    }
    const float a = coverage;
    if (oit && a <= 0.0) { return; }

    const int radius = pointFootprintRadius(point, file, params.viewMatrix, params.projectionMatrix, params.screenSize, params.pointSizeMode, params.minimumPointSize, params.maximumPointSize, params.pointSizeScale);

    // Motion blur: sweep the splat back toward its previous screen position
    // (camera velocity via prevTransform, plus displacement velocity).
    int mbSamples = 1;
    float2 mbStep = float2(0.0);
    if (motionBlurOn) {
        float3 prevPoint = base;
        if (params.applyDisplacement != 0) { prevPoint += prevDisplacements[pointIndex]; }
        const float4 prevClip = file.prevTransform * float4(prevPoint, 1.0);
        if (prevClip.w > 0.0) {
            const float3 prevNdc = prevClip.xyz / prevClip.w;
            int2 prevPixel = int2((prevNdc.xy * 0.5 + 0.5) * float2(params.screenSize));
            prevPixel.y = params.screenSize.y - 1 - prevPixel.y;
            float2 vel = float2(pixelCoord - prevPixel) * params.motionBlur;
            float len = length(vel);
            if (len > params.motionBlurMaxSpread) { vel *= params.motionBlurMaxSpread / len; len = params.motionBlurMaxSpread; }
            if (len > 0.75) {
                mbSamples = clamp(int(ceil(len)), 1, params.motionBlurSamples);
                mbStep = vel / float(max(mbSamples - 1, 1));
            }
        }
    }

    const bool aa = params.antialiasEdges != 0;
    const float aN = a / float(mbSamples);
    const float kS = 4096.0;
    // Constant fixed-point contribution for the OIT path (per-pixel weight = aN).
    const uint caR0 = uint(float(r) * (1.0 / 255.0) * aN * kS + 0.5);
    const uint caG0 = uint(float(g) * (1.0 / 255.0) * aN * kS + 0.5);
    const uint caB0 = uint(float(b) * (1.0 / 255.0) * aN * kS + 0.5);
    const uint caA0 = uint(aN * kS + 0.5);
    // Normalized color for the edge-AA path (per-pixel coverage weight).
    const float3 cN = float3(float(r), float(g), float(b)) * (1.0 / 255.0);

    for (int s = 0; s < mbSamples; s++) {
        const int2 center = pixelCoord - int2(round(mbStep * float(s)));
        for (int oy = -radius; oy <= radius; oy++) {
            const int ty = center.y + oy;
            if (ty < 0 || ty >= params.screenSize.y) { continue; }
            const int halfW = pointFootprintHalfWidth(oy, radius);
            const int x0 = max(center.x - halfW, 0);
            const int x1 = min(center.x + halfW, params.screenSize.x - 1);
            const uint rowBase = uint(ty * params.screenSize.x);
            for (int tx = x0; tx <= x1; tx++) {
                const uint pixelIndex = rowBase + uint(tx);

                // Opaque accumulation (incl. edge-AA) is depth-tested against the
                // settled nearest-surface depth: no depth = nothing to draw.
                //
                // Coverage-mode OIT is depth-tested too, but leniently: only points
                // that were opaque enough to occlude wrote depth (see the depth
                // pass), so `cd == 0` means "covered only by translucent points"
                // and must still accumulate. Without this test the accumulation is
                // an x-ray — every surface along the ray averages together even at
                // tint alpha 0. Pure motion-blur OIT (coverageMode off) keeps its
                // untested accumulation; when both are on, coverage mode wins.
                if (!oit) {
                    const uint cd = pixels[pixelIndex].depth;
                    if (cd == 0u) { continue; }
                    if (ndcZ < uintToDepthReverseZ(cd) * (1.0 - params.depthTolerance)) { continue; }
                } else if (coverageMode) {
                    const uint cd = pixels[pixelIndex].depth;
                    if (cd != 0u && ndcZ < uintToDepthReverseZ(cd) * (1.0 - params.depthTolerance)) { continue; }
                }

                if (aa) {
                    // Edge AA still needs the per-cell fractional distance; the
                    // row bounds only remove the cells whose coverage is 0.
                    const float cov = pointFootprintCoverage(int2(tx - center.x, oy), radius);
                    if (cov <= 0.0) { continue; }
                    const float w = cov * aN;
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].red, uint(cN.x * w * kS + 0.5), memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].green, uint(cN.y * w * kS + 0.5), memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].blue, uint(cN.z * w * kS + 0.5), memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].count, uint(w * kS + 0.5), memory_order_relaxed);
                } else if (oit) {
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].red, caR0, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].green, caG0, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].blue, caB0, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].count, caA0, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].red, r, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].green, g, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].blue, b, memory_order_relaxed);
                    atomic_fetch_add_explicit((device atomic_uint *)&pixels[pixelIndex].count, 1u, memory_order_relaxed);
                }
            }
        }
    }
}
