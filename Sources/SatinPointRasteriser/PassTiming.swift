import Foundation
import Metal

/// One rasteriser pass's GPU time for a single completed frame.
///
/// Produced by ``PointRasteriser/lastPassTimings`` /
/// ``PointRasteriser/onPassTimings`` when ``PointRasteriser/isPassTimingEnabled``
/// is on. A pass that encodes several dispatches into one encoder (e.g. the
/// depth pass over N clouds) reports **one** entry covering the whole encoder;
/// a pass that runs several encoders (hole fill iterations) reports one entry
/// per encoder, all sharing the same label.
public struct PassTimings: Sendable, Equatable {
    /// The encoder's label, minus the rasteriser's own `label.` prefix — e.g.
    /// `LODSelect`, `Depth`, `Color`, `Clear`, `Resolve`, `HoleFill`.
    public let label: String
    /// GPU time between this encoder's start and end stage boundaries.
    public let gpuMilliseconds: Double

    public init(label: String, gpuMilliseconds: Double) {
        self.label = label
        self.gpuMilliseconds = gpuMilliseconds
    }
}

/// Per-encoder GPU timestamp sampling for the rasteriser's passes.
///
/// **Mechanism.** Every compute/blit encoder the rasteriser creates is made from
/// a pass *descriptor* carrying a `sampleBufferAttachments[0]` pointing at a
/// shared `MTLCounterSampleBuffer`, with start/end sample indices at the
/// encoder's **stage boundaries** (`MTLCounterSamplingPoint.atStageBoundary`).
/// The GPU writes a timestamp at each boundary; the difference is that
/// encoder's GPU time. When timing is off, encoders are created through the
/// plain `makeComputeCommandEncoder` / `makeBlitCommandEncoder` path and this
/// type does nothing but a `Bool` test — no allocation, no descriptor, no
/// behavioral change.
///
/// **Frame boundaries.** A "frame" is one `MTLCommandBuffer`: the first slot
/// reserved against a command buffer the recorder hasn't seen starts a new
/// frame, and ``finish(_:)`` (called at the end of `PointRasteriser.encode`)
/// snapshots the reservations and attaches a completion handler that resolves
/// them. Timings therefore land **after** the command buffer completes — one
/// frame of latency for a pipelined renderer.
///
/// **Clock domain.** Counter timestamps are GPU ticks. They are converted to
/// nanoseconds with the ratio between the CPU and GPU clocks measured by
/// `MTLDevice.sampleTimestamps` over the recorder's whole lifetime (a long
/// baseline; the first frame or two use a short one and can be slightly off).
final class PassTimingRecorder: @unchecked Sendable {
    /// Timestamp pairs per sample buffer — 32 encoders' worth, comfortably more
    /// than any single frame of the pipeline encodes.
    private static let maxPassesPerFrame = 32
    /// Rotating sample buffers, so a frame still in flight isn't overwritten by
    /// the next frame's encoders before its completion handler resolves it.
    private static let ringSize = 3

    private let device: MTLDevice

    /// `true` when the device can sample counters at encoder stage boundaries
    /// and a timestamp sample buffer could be created. `false` disables timing
    /// permanently (``isEnabled`` stays `false`).
    private(set) var isSupported = false

    /// Turn per-pass sampling on. Reading it is the only cost paid while off.
    var isEnabled = false {
        didSet {
            guard isEnabled, !isSupported else { return }
            isEnabled = false
        }
    }

    /// Stripped from recorded labels so `PointRasteriser.LODSelect` reports as
    /// `LODSelect` alongside the processor-created `Clear` / `Resolve`.
    var labelPrefix = ""

    /// Called on the command buffer's completion thread with each frame's
    /// timings, right after ``latest`` is updated.
    var onTimings: (([PassTimings]) -> Void)?

    // MARK: - Resolved results

    private let resultsLock = NSLock()
    private var latest: [PassTimings] = []

    /// The most recently *completed* frame's per-pass timings.
    var snapshot: [PassTimings] {
        resultsLock.withLock { latest }
    }

    // MARK: - Sampling state (encoder thread only)

    private var sampleBuffers: [MTLCounterSampleBuffer] = []
    private var ringIndex = 0
    /// The command buffer the in-progress frame is being encoded into.
    private var currentCommandBuffer: MTLCommandBuffer?
    private var cursor = 0
    private var pending: [(label: String, start: Int, end: Int)] = []

    // MARK: - Clock correlation

    private let baseCPUTimestamp: MTLTimestamp
    private let baseGPUTimestamp: MTLTimestamp

    init(device: MTLDevice) {
        self.device = device
        let (cpu, gpu) = device.sampleTimestamps()
        baseCPUTimestamp = cpu
        baseGPUTimestamp = gpu
        isSupported = device.supportsCounterSampling(.atStageBoundary) && makeSampleBuffers()
    }

    /// Why timing is unavailable, or `nil` when it is. Surfaced through the
    /// diagnostics channel the first time timing is switched on.
    var unsupportedReason: String? {
        guard !isSupported else { return nil }
        if !device.supportsCounterSampling(.atStageBoundary) {
            return """
            this device does not support MTLCounterSamplingPoint.atStageBoundary, \
            so per-encoder GPU timestamps cannot be sampled. isPassTimingEnabled \
            stays false and lastPassTimings stays empty.
            """
        }
        return """
        no MTLCommonCounterSet.timestamp counter set (or the sample buffer could not \
        be allocated), so per-encoder GPU timestamps cannot be sampled. \
        isPassTimingEnabled stays false and lastPassTimings stays empty.
        """
    }

    private func makeSampleBuffers() -> Bool {
        guard let counterSet = device.counterSets?.first(where: {
            $0.name == MTLCommonCounterSet.timestamp.rawValue
        }) else { return false }

        var buffers: [MTLCounterSampleBuffer] = []
        for index in 0 ..< Self.ringSize {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = counterSet
            descriptor.storageMode = .shared
            descriptor.sampleCount = Self.maxPassesPerFrame * 2
            descriptor.label = "PointRasteriser.PassTimestamps[\(index)]"
            guard let buffer = try? device.makeCounterSampleBuffer(descriptor: descriptor) else {
                return false
            }
            buffers.append(buffer)
        }
        sampleBuffers = buffers
        return true
    }

    // MARK: - Encoder creation

    /// A compute encoder for `label`, timed when enabled. `dispatchType`
    /// matches what the untimed path would have used, so switching timing on
    /// cannot change dispatch semantics.
    func makeComputeEncoder(
        _ commandBuffer: MTLCommandBuffer,
        label: String,
        dispatchType: MTLDispatchType = .serial
    ) -> MTLComputeCommandEncoder? {
        var encoder: MTLComputeCommandEncoder?
        if let slot = reserveSlot(label: label, commandBuffer: commandBuffer) {
            let descriptor = MTLComputePassDescriptor()
            descriptor.dispatchType = dispatchType
            if let attachment = descriptor.sampleBufferAttachments[0] {
                attachment.sampleBuffer = slot.buffer
                attachment.startOfEncoderSampleIndex = slot.start
                attachment.endOfEncoderSampleIndex = slot.end
            }
            encoder = commandBuffer.makeComputeCommandEncoder(descriptor: descriptor)
        }
        if encoder == nil {
            encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: dispatchType)
        }
        encoder?.label = label
        return encoder
    }

    /// A blit encoder for `label`, timed when enabled.
    func makeBlitEncoder(_ commandBuffer: MTLCommandBuffer, label: String) -> MTLBlitCommandEncoder? {
        var encoder: MTLBlitCommandEncoder?
        if let slot = reserveSlot(label: label, commandBuffer: commandBuffer) {
            let descriptor = MTLBlitPassDescriptor()
            if let attachment = descriptor.sampleBufferAttachments[0] {
                attachment.sampleBuffer = slot.buffer
                attachment.startOfEncoderSampleIndex = slot.start
                attachment.endOfEncoderSampleIndex = slot.end
            }
            encoder = commandBuffer.makeBlitCommandEncoder(descriptor: descriptor)
        }
        if encoder == nil {
            encoder = commandBuffer.makeBlitCommandEncoder()
        }
        encoder?.label = label
        return encoder
    }

    private func reserveSlot(
        label: String,
        commandBuffer: MTLCommandBuffer
    ) -> (buffer: MTLCounterSampleBuffer, start: Int, end: Int)? {
        guard isEnabled, !sampleBuffers.isEmpty else { return nil }

        if currentCommandBuffer !== commandBuffer {
            currentCommandBuffer = commandBuffer
            ringIndex = (ringIndex + 1) % sampleBuffers.count
            cursor = 0
            pending.removeAll(keepingCapacity: true)
        }
        guard cursor + 2 <= Self.maxPassesPerFrame * 2 else { return nil }

        let start = cursor
        cursor += 2
        let trimmed = labelPrefix.isEmpty || !label.hasPrefix(labelPrefix)
            ? label
            : String(label.dropFirst(labelPrefix.count))
        pending.append((label: trimmed, start: start, end: start + 1))
        return (sampleBuffers[ringIndex], start, start + 1)
    }

    /// Close the frame being encoded into `commandBuffer`: snapshot its
    /// reservations and resolve them once the GPU is done. A no-op if nothing
    /// was reserved against this command buffer.
    func finish(_ commandBuffer: MTLCommandBuffer) {
        guard isEnabled, currentCommandBuffer === commandBuffer, !pending.isEmpty else { return }
        let frame = pending
        // The completion handler only *reads* this frame's slice of a buffer the
        // ring guarantees no in-flight frame is writing; Metal's protocol types
        // are simply not `Sendable`-annotated.
        nonisolated(unsafe) let buffer = sampleBuffers[ringIndex]
        let count = cursor
        currentCommandBuffer = nil
        pending = []
        cursor = 0

        commandBuffer.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            let timings = self.resolve(buffer: buffer, sampleCount: count, frame: frame)
            guard !timings.isEmpty else { return }
            self.resultsLock.withLock { self.latest = timings }
            self.onTimings?(timings)
        }
    }

    private func resolve(
        buffer: MTLCounterSampleBuffer,
        sampleCount: Int,
        frame: [(label: String, start: Int, end: Int)]
    ) -> [PassTimings] {
        guard let data = try? buffer.resolveCounterRange(0 ..< sampleCount) else { return [] }
        let samples = data.withUnsafeBytes { raw -> [MTLTimestamp] in
            let count = raw.count / MemoryLayout<MTLCounterResultTimestamp>.stride
            let base = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return (0 ..< count).map { base[$0].timestamp }
        }
        let nsPerTick = nanosecondsPerGPUTick()
        var out: [PassTimings] = []
        out.reserveCapacity(frame.count)
        for entry in frame {
            guard entry.end < samples.count else { continue }
            let start = samples[entry.start]
            let end = samples[entry.end]
            // MTLCounterErrorValue marks a boundary the GPU could not sample.
            guard start != MTLCounterErrorValue, end != MTLCounterErrorValue, end >= start else { continue }
            out.append(PassTimings(
                label: entry.label,
                gpuMilliseconds: Double(end - start) * nsPerTick / 1_000_000.0
            ))
        }
        return out
    }

    /// GPU-tick → nanosecond scale, from the CPU/GPU clock pair sampled at init
    /// versus one sampled now. On Apple silicon this is ~1.0 (GPU timestamps are
    /// already nanoseconds); the correlation keeps it honest elsewhere.
    private func nanosecondsPerGPUTick() -> Double {
        let (cpu, gpu) = device.sampleTimestamps()
        guard cpu > baseCPUTimestamp, gpu > baseGPUTimestamp else { return 1.0 }
        let cpuSpan = Double(cpu - baseCPUTimestamp)
        let gpuSpan = Double(gpu - baseGPUTimestamp)
        // Too short a baseline is dominated by sampling quantization; 1 ms of
        // wall clock is plenty to pin a ratio that is ~1 to begin with.
        guard gpuSpan > 1_000_000 else { return 1.0 }
        return cpuSpan / gpuSpan
    }
}
