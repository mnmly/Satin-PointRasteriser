import Foundation

/// Auto-generated Metal preambles prepended to user Displacement / Tint sketch
/// kernels before compile. They expose the same `scr_*` helpers, `RasterBatch`,
/// slot macros, and `SCR_*_KERNEL_BUFFERS` declarations as
/// Satin-ComputeRasteriser, so existing sketches compile unchanged.
///
/// Internal difference (transparent to sketches): `scr_resolve*Thread`
/// binary-searches the batch table by `firstPoint` because this package packs
/// points contiguously rather than in fixed-stride slots.
///
/// - Important: these strings are the **sketch ABI**. Every user kernel is
///   compiled against this exact text, so the two published preambles are pinned
///   byte-for-byte by `ScrSketchPreambleTests` against reference copies. Both are
///   emitted from one template (``preamble(effect:slotPrefix:infoType:...)``);
///   the column padding below is what keeps that template's output identical to
///   the hand-written originals, so treat the widths as load-bearing.
enum ScrSketchPreamble {
    /// Shared helper body (decode + colour) parameterised by nothing — identical
    /// across both passes.
    private static let decodeHelpers = """
    #define SCR_STEPS_30BIT 1073741824.0f
    #define SCR_STEPS_20BIT 1048576.0f
    #define SCR_STEPS_10BIT 1024.0f
    #define SCR_MASK_10BIT  1023u

    typedef struct {
        int  state;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        uint numPoints;
        uint firstPoint;
        uint fileIndex;
        uint scr_padding3, scr_padding4, scr_padding5, scr_padding6, scr_padding7, scr_padding8;
    } RasterBatch;

    inline uint scr_unpack10(uint encoded, uint shift) {
        return (encoded >> shift) & SCR_MASK_10BIT;
    }

    inline float3 scr_decodePointAt(
        uint pointIndex,
        RasterBatch batch,
        device const uint *xyzLow,
        device const uint *xyzMed,
        device const uint *xyzHigh,
        device const uchar *levels)
    {
        const float3 wgMin = float3(batch.minX, batch.minY, batch.minZ);
        const float3 wgSize = max(
            float3(batch.maxX, batch.maxY, batch.maxZ) - wgMin,
            float3(1e-6));
        const int level = int(uint(levels[pointIndex]) & 0x7u);
        if (level == 0) {
            const uint low  = xyzLow[pointIndex];
            const uint med  = xyzMed[pointIndex];
            const uint high = xyzHigh[pointIndex];
            const uint x = (scr_unpack10(low,  0) << 20) | (scr_unpack10(med,  0) << 10) | scr_unpack10(high,  0);
            const uint y = (scr_unpack10(low, 10) << 20) | (scr_unpack10(med, 10) << 10) | scr_unpack10(high, 10);
            const uint z = (scr_unpack10(low, 20) << 20) | (scr_unpack10(med, 20) << 10) | scr_unpack10(high, 20);
            return float3(x, y, z) * (wgSize / SCR_STEPS_30BIT) + wgMin;
        }
        if (level == 1) {
            const uint low = xyzLow[pointIndex];
            const uint med = xyzMed[pointIndex];
            const uint x = (scr_unpack10(low,  0) << 10) | scr_unpack10(med,  0);
            const uint y = (scr_unpack10(low, 10) << 10) | scr_unpack10(med, 10);
            const uint z = (scr_unpack10(low, 20) << 10) | scr_unpack10(med, 20);
            return float3(x, y, z) * (wgSize / SCR_STEPS_20BIT) + wgMin;
        }
        const uint low = xyzLow[pointIndex];
        const uint x = scr_unpack10(low,  0);
        const uint y = scr_unpack10(low, 10);
        const uint z = scr_unpack10(low, 20);
        return float3(x, y, z) * (wgSize / SCR_STEPS_10BIT) + wgMin;
    }

    // Decode a point's native colour (packed RGBA8, little-endian) to 0..1 rgba.
    inline float4 scr_decodeColorAt(uint pointIndex, device const uint *colors) {
        const uint c = colors[pointIndex];
        return float4(float( c        & 0xffu),
                      float((c >>  8) & 0xffu),
                      float((c >> 16) & 0xffu),
                      float((c >> 24) & 0xffu)) * (1.0 / 255.0);
    }
    """

    /// Right-pad with spaces to `width` (never truncates). The generated MSL is
    /// column-aligned for readability in a sketch author's error messages; these
    /// widths reproduce the original hand-written layout exactly.
    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    /// The buffer-slot `#define` block, e.g. `#define SCR_DISP_BUF_BATCHES   0`.
    /// Slot values are the ABI (0–7 auto-bound, 8–15 user).
    private static func slotDefines(prefix: String) -> String {
        let slots = [
            "BATCHES", "XYZ_LOW", "XYZ_MED", "XYZ_HIGH", "LEVELS", "OUT", "INFO", "COLORS",
            "USER0", "USER1", "USER2", "USER3", "USER4", "USER5", "USER6", "USER7",
        ]
        return slots.enumerated()
            .map { "#define " + pad("\(prefix)_\($1)", 23) + "\($0)" }
            .joined(separator: "\n")
    }

    /// The `scr_resolve*Thread` body: binary-search the batch table by
    /// `firstPoint` (contiguous packing) — id is the pack-order point index.
    private static func resolveThread(fn: String, infoType: String) -> String {
        """
        inline bool \(fn)(
            uint id,
            constant \(infoType) &info,
            device const RasterBatch *batches,
            thread RasterBatch &batch,
            thread uint &pointIndex,
            thread uint &localOffset)
        {
            if (id >= info.scr_totalPoints) return false;
            uint lo = 0u;
            uint hi = info.scr_batchCount; // exclusive
            while (lo + 1u < hi) {
                const uint mid = (lo + hi) >> 1u;
                if (batches[mid].firstPoint <= id) lo = mid; else hi = mid;
            }
            batch = batches[lo];
            if (batch.state == 0) return false;
            localOffset = id - batch.firstPoint;
            if (localOffset >= batch.numPoints) return false; // thread in a partially-filled slot's unwritten tail
            pointIndex = id;
            return true;
        }
        """
    }

    /// The `SCR_*_KERNEL_BUFFERS` macro: the eight auto-bound parameters, each
    /// declaration padded to a fixed column before its `[[buffer(...)]]`.
    private static func kernelBuffersMacro(name: String, slotPrefix: String, infoType: String, outputType: String, outputName: String) -> String {
        let declarationColumn = 45
        let parameters: [(declaration: String, slot: String)] = [
            ("device const RasterBatch *batches", "BATCHES"),
            ("device const uint        *xyzLow", "XYZ_LOW"),
            ("device const uint        *xyzMed", "XYZ_MED"),
            ("device const uint        *xyzHigh", "XYZ_HIGH"),
            ("device const uchar       *levels", "LEVELS"),
            ("device       " + pad(outputType, 12) + "*" + outputName, "OUT"),
            ("constant     \(infoType) &_scrInfo", "INFO"),
            ("device const uint        *colors", "COLORS"),
        ]
        let lines = parameters.map { "    " + pad($0.declaration, declarationColumn) + "[[buffer(\(slotPrefix)_\($0.slot))]]" }
        return "#define \(name) \\\n" + lines.joined(separator: ", \\\n")
    }

    /// One preamble. The only differences between the two published strings are
    /// the arguments here.
    private static func preamble(
        effect: String,
        slotPrefix: String,
        infoType: String,
        resolveFunction: String,
        kernelBuffersMacroName: String,
        outputType: String,
        outputName: String
    ) -> String {
        """
        // Auto-generated \(effect) preamble — SatinPointRasteriser.
        #include <metal_stdlib>
        using namespace metal;

        \(decodeHelpers)

        \(slotDefines(prefix: slotPrefix))

        typedef struct {
            uint pointsPerBatch;
            uint scr_batchCount;
            uint scr_totalPoints;
            uint scr_reserved;
        } \(infoType);

        \(resolveThread(fn: resolveFunction, infoType: infoType))

        \(kernelBuffersMacro(name: kernelBuffersMacroName, slotPrefix: slotPrefix, infoType: infoType, outputType: outputType, outputName: outputName))

        """
    }

    static let displacement: String = preamble(
        effect: "displacement",
        slotPrefix: "SCR_DISP_BUF",
        infoType: "ScrDisplacementInfo",
        resolveFunction: "scr_resolveDisplacementThread",
        kernelBuffersMacroName: "SCR_DISPLACEMENT_KERNEL_BUFFERS",
        outputType: "float3",
        outputName: "displacements"
    )

    static let tint: String = preamble(
        effect: "tint",
        slotPrefix: "SCR_TINT_BUF",
        infoType: "ScrTintInfo",
        resolveFunction: "scr_resolveTintThread",
        kernelBuffersMacroName: "SCR_TINT_KERNEL_BUFFERS",
        outputType: "float4",
        outputName: "tints"
    )
}
