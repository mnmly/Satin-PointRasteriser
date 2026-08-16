import Foundation
import Metal
import Satin
import Testing
@testable import SatinPointRasteriser

@Test func sharedTypeStridesMatchMetalExpectations() {
    #expect(PointRasteriserLayout.rasterBatchStride == 64)
    #expect(PointRasteriserLayout.rasterFileStride == 256)
    #expect(PointRasteriserLayout.rasterPixelStride == 20) // 5 × uint, 4-B aligned
    #expect(PointRasteriserLayout.dispatchArgsStride == 12)
    #expect(MemoryLayout<UInt64>.stride == 8)
}

// Guards the cross-package memcpy from a streaming source's RasterBatch into
// this package's RasterBatch. Field offsets here must match exactly;
// mismatches would silently corrupt batch metadata.
@Test func rasterBatchFieldOffsetsMatchStreamingLayout() {
    #expect(MemoryLayout<RasterBatch>.offset(of: \.state) == 0)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.minX) == 4)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.maxZ) == 24)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.numPoints) == 28)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.firstPoint) == 32)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.fileIndex) == 36)
}

@Test func rasterBatchDefaultsToResident() {
    let batch = RasterBatch(min: .zero, max: .one, numPoints: 1, firstPoint: 0)
    #expect(batch.state == 1)
}

// Full byte-layout guard for the slot-pool `addBatches` memcpy path (Slice 8a).
// A streaming source hands over chunk metadata as blobs of its own
// `StreamingRasterBatch`; this package memcpy's them into `RasterBatch`, so the
// two must be byte-identical. Offsets/stride are hardcoded (mirrors the sibling's
// LayoutTests approach) — do NOT import the streaming target here.
@Test func rasterBatchIsByteIdenticalToStreamingContract() {
    #expect(MemoryLayout<RasterBatch>.stride == 64)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.state) == 0)      // int32
    #expect(MemoryLayout<RasterBatch>.offset(of: \.minX) == 4)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.minY) == 8)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.minZ) == 12)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.maxX) == 16)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.maxY) == 20)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.maxZ) == 24)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.numPoints) == 28) // uint32
    #expect(MemoryLayout<RasterBatch>.offset(of: \.firstPoint) == 32)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.fileIndex) == 36)
    // lodCum01..lodCum67 + padding7/8 (the LOD cumulative-count words) occupy 40..63.
    #expect(MemoryLayout<RasterBatch>.offset(of: \.lodCum01) == 40)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.lodCum23) == 44)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.lodCum45) == 48)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.lodCum67) == 52)
    #expect(MemoryLayout<RasterBatch>.offset(of: \.padding8) == 60)
}

@Test func lodCloudLayoutStridesMatchPackedFloat3AndUInt() {
    #expect(LODCloudLayout.positionStride == 12)
    #expect(LODCloudLayout.colorStride == 4)
    #expect(LODCloudLayout.sourceIndexStride == 4)
}

@Test func fixturePackingProducesConsistentCounts() {
    let packed = PointCloudFixtures.cubeGrid(pointsPerAxis: 4)
    #expect(packed.pointCount == 64)
    #expect(packed.colors.count == packed.pointCount)
    #expect(packed.xyzLow.count == packed.pointCount)
    #expect(packed.xyzMed.count == packed.pointCount)
    #expect(packed.xyzHigh.count == packed.pointCount)
    #expect(!packed.batches.isEmpty)
    #expect(packed.files.count == 1)
}

// The Swift structs/constants in PointRasteriserTypes.swift are a hand-written
// mirror of Pipelines/PointRasteriserTypes.h. Nothing fails to build when the
// two drift — the GPU just reads garbage — so ask the Metal compiler itself
// what it sees and compare. Slot order matches `probeSharedTypeConstants`.
@Test func sharedTypeConstantsMatchMetal() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { return }

    let url = PointRasteriserResources.pipelinesURL
        .appendingPathComponent("Probe")
        .appendingPathComponent("Shaders.metal")
    let source = try MetalFileCompiler(watch: false).parse(url)
    let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
    let function = try #require(library.makeFunction(name: "probeSharedTypeConstants"))
    let pipeline = try device.makeComputePipelineState(function: function)

    let slots = 8
    let out = try #require(device.makeBuffer(length: slots * MemoryLayout<UInt32>.stride, options: .storageModeShared))
    out.contents().initializeMemory(as: UInt32.self, repeating: 0, count: slots)

    let queue = try #require(device.makeCommandQueue())
    let commandBuffer = try #require(queue.makeCommandBuffer())
    let encoder = try #require(commandBuffer.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(out, offset: 0, index: 0)
    encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    encoder.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    #expect(commandBuffer.error == nil)

    let values = UnsafeBufferPointer(start: out.contents().bindMemory(to: UInt32.self, capacity: slots), count: slots)
    #expect(Int(values[0]) == pointRasteriserThreadsPerGroup)
    #expect(values[1] == pointRasteriserSteps30Bit)
    #expect(values[2] == pointRasteriserMask10Bit)
    #expect(Int(values[3]) == PointRasteriserLayout.rasterBatchStride)
    #expect(Int(values[4]) == PointRasteriserLayout.rasterFileStride)
    #expect(Int(values[5]) == PointRasteriserLayout.rasterPixelStride)
    #expect(Int(values[6]) == PointRasteriserLayout.dispatchArgsStride)
    #expect(Int(values[7]) == MemoryLayout<RasterBatch>.offset(of: \.lodCum01))
}
