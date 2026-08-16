#include <metal_stdlib>
using namespace metal;
// After `using namespace metal;` — RasterFile's float4x4 needs the metal
// namespace in scope (this file is compiled standalone, without Satin's preamble).
#include "../PointRasteriserTypes.h"

// 64-bit buffer atomic min/max (`atomic_max_explicit`/`atomic_min_explicit` on
// `atomic_ulong`) require MSL 3.1 and are only enabled by the compiler when
// `__HAVE_ATOMIC_ULONG_MIN_MAX__` is defined (Apple9+ GPUs, e.g. M5-class).
// Note this is the `atomic_max_explicit`/`atomic_min_explicit` overload set,
// NOT `atomic_fetch_max_explicit` — the fetch-and-return-old-value family
// only supports 32-bit int/uint in this Metal version, even under MSL 3.1.
// Gated so this file still compiles on toolchains/devices without the
// extension; on hardware that can't run it, `RasteriserCapabilities.verify64BitAtomics`
// simply reports `false` without dispatching.
#if defined(__HAVE_ATOMIC_ULONG_MIN_MAX__)

// Applies `atomic_max_explicit` to `result` for each of `count` input values —
// the minimal probe RasteriserCapabilities uses to confirm 64-bit buffer
// atomics actually work on the current device/driver, not just that the
// shader compiles.
kernel void probeAtomicULongMax(
    device atomic_ulong *result [[buffer(0)]],
    constant ulong *inputs [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) {
        return;
    }
    atomic_max_explicit(result, inputs[gid], memory_order_relaxed);
}

#else

// Fallback stub so the library still compiles on toolchains/devices without
// 64-bit buffer atomic support; leaves `result` untouched so the caller's
// max-of-inputs check fails and `verify64BitAtomics` reports `false`.
kernel void probeAtomicULongMax(
    device uint *result [[buffer(0)]],
    constant uint *inputs [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)result;
    (void)inputs;
    (void)count;
    (void)gid;
}

#endif

// ---------------------------------------------------------------------------
// Shared-ABI parity probe.
//
// Every cross-language constant and struct stride in PointRasteriserTypes.h is
// mirrored by hand on the Swift side (PointRasteriserTypes.swift). A drift in
// either direction silently corrupts GPU data rather than failing to build, so
// this kernel reports the Metal compiler's view of them and
// `sharedTypeConstantsMatchMetal` (LayoutTests) compares it against Swift's.
//
// Slot order — keep in sync with the test:
//   0 PR_THREADS_PER_GROUP     4 sizeof(RasterFile)
//   1 PR_STEPS_30BIT           5 sizeof(RasterPixel)
//   2 PR_MASK_10BIT            6 sizeof(CRDispatchArgs)
//   3 sizeof(RasterBatch)      7 offsetof(RasterBatch, lodCum01)
kernel void probeSharedTypeConstants(
    device uint *out [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0) {
        return;
    }
    out[0] = uint(PR_THREADS_PER_GROUP);
    out[1] = uint(PR_STEPS_30BIT);
    out[2] = PR_MASK_10BIT;
    out[3] = uint(sizeof(RasterBatch));
    out[4] = uint(sizeof(RasterFile));
    out[5] = uint(sizeof(RasterPixel));
    out[6] = uint(sizeof(CRDispatchArgs));
    RasterBatch probe;
    out[7] = uint((thread const uchar *)&probe.lodCum01 - (thread const uchar *)&probe);
}
