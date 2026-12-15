import Foundation
import Metal
import Satin

/// Shared base for the rasteriser's compute passes. Adds an ``encode(into:)``
/// path so several clouds can be dispatched into one caller-owned encoder per
/// phase (the uniform ring is advanced once, before the loop), plus a hook for
/// bindings the standard path can't express (a buffer bound at a non-zero
/// offset, or a `setBytes` scalar). Faithful port of Satin-ComputeRasteriser's
/// `BaseComputeRasteriserProcessor`.
class BasePointRasteriserProcessor: ComputeProcessor {
    /// Hook for subclasses to bind resources the base bind path can't express
    /// (e.g. an `MTLBuffer` at a non-zero offset re-applied after the standard
    /// binding, which always uses offset 0, or a per-dispatch `setBytes`).
    func applyAdditionalBindings(_ computeEncoder: MTLComputeCommandEncoder) {}

    // MARK: - Uniform push

    /// Push **every** uniform this processor owns, in one place.
    ///
    /// Uniform values reach the kernel through Satin's name-keyed `set(_:_:)`,
    /// which means a value that is never pushed is simply a dead knob with no
    /// other signal. Each processor therefore declares its pushes exactly once,
    /// here; ``setup()`` (below) and every property `didSet` both funnel through
    /// this method, so the two can't drift apart when a uniform is added.
    /// Subclasses override and call `super`.
    func pushUniforms() {}

    /// Re-pushes every uniform after Satin (re)builds the parameter group for a
    /// freshly compiled shader — the values a processor was configured with
    /// before its pipeline existed must survive a live shader reload.
    override func setup() {
        super.setup()
        pushUniforms()
    }

    // MARK: - Diagnostics

    /// Where setup problems this processor detects go. ``PointRasteriser``
    /// injects a sink (capturing itself weakly) into every processor it builds;
    /// a standalone processor leaves it nil and stays silent as before.
    var diagnosticSink: PointRasteriserDiagnosticSink?

    // MARK: - Pass timing

    /// The owning rasteriser's per-pass GPU timer, so the encoder
    /// ``encodeIfReady(_:isReady:configure:)`` creates can carry timestamp
    /// sample-buffer attachments. `nil` (a standalone processor), or the
    /// recorder with timing off, both take the plain encoder path.
    var passTimer: PassTimingRecorder?

    /// The kernel function Satin actually looks up for this processor:
    /// `label.camelCase + "Update"`. `camelCase` lowercases the **whole** leading
    /// run of capitals, so `LODSelect` resolves to `lodselectUpdate` — not
    /// `lodSelectUpdate`.
    var expectedKernelName: String { label.camelCase + "Update" }

    private var reportedMissingPipeline = false
    /// Parameter count at the last uniform-name audit; `-1` = never audited.
    private var auditedParameterCount = -1

    func reportDiagnostic(_ severity: PointRasteriserDiagnostic.Severity, _ message: String) {
        diagnosticSink?(PointRasteriserDiagnostic(severity: severity, pass: label, message: message))
    }

    /// Both encode paths funnel through here *before* their guards: a pass that
    /// quietly dispatches nothing (no pipeline) or pushes a uniform the kernel
    /// never declares is exactly the black-screen/dead-knob failure the
    /// diagnostics channel exists for.
    private func reportSetupProblemsIfNeeded() {
        guard updatePipeline != nil else {
            reportMissingPipelineIfNeeded()
            return
        }
        auditUniformNamesIfNeeded()
    }

    private func reportMissingPipelineIfNeeded() {
        guard !reportedMissingPipeline else { return }
        reportedMissingPipeline = true

        let file = pipelineURL.deletingLastPathComponent().lastPathComponent
            + "/" + pipelineURL.lastPathComponent
        var message = """
        no compute pipeline — this pass dispatched nothing. \
        Satin looks for `kernel void \(expectedKernelName)` in \(file). \
        Either the kernel name doesn't match (it is derived from the processor's \
        class name, and a leading run of capitals is lowercased whole: \
        `LODSelect` → `lodselect`), or the shader failed to compile.
        """
        if let error = shader?.updatePipelineError {
            message += " Pipeline error: \(error.localizedDescription)"
        }
        reportDiagnostic(.error, message)
    }

    /// Uniforms are pushed by name through Satin's `set(_:_:)`, which **appends**
    /// a brand-new parameter when the name (or its type) doesn't match one the
    /// kernel declares — the value then lands in a parameter nothing reads, with
    /// no other signal. The kernel's own parameter list is `shader.parameters`;
    /// anything in ours that isn't in it was invented by a `set` call. Only
    /// re-scanned when a parameter actually appeared, so the steady state is one
    /// integer compare per encode.
    private func auditUniformNamesIfNeeded() {
        guard let declared = shader?.parameters, !declared.params.isEmpty else { return }
        let count = parameters.params.count
        guard count != auditedParameterCount else { return }
        auditedParameterCount = count

        for parameter in parameters.params where declared.paramsMap[parameter.label] == nil {
            // `get` also matches the kernel's Title Case spelling, so a hit here
            // means the name is right but the pushed type isn't.
            if let mismatch = declared.get(parameter.label) {
                reportDiagnostic(.error, """
                uniform `\(parameter.label)` was pushed as \(type(of: parameter)) but \
                `\(expectedKernelName)` declares it as \(type(of: mismatch)) — the value \
                never reaches the shader.
                """)
            } else {
                reportDiagnostic(.error, """
                uniform `\(parameter.label)` was pushed via set(...) but \
                `\(expectedKernelName)` declares no such member — the value never reaches \
                the shader. Declared uniforms: \(declared.params.map(\.label).joined(separator: ", ")).
                """)
            }
        }
    }

    /// Encode one dispatch into a caller-owned encoder: pipeline state, uniform
    /// slot, buffer/texture bindings, ``applyAdditionalBindings(_:)``,
    /// `configure`, `preCompute`, dispatch. Does **not** create/end the encoder
    /// and does **not** call `update()` — the caller advances the uniform ring
    /// once per frame before its dispatch loop, so every dispatch sharing the
    /// encoder reads the same uniform slot. Per-dispatch values must therefore
    /// be raw buffer bindings or `setBytes`, never uniform parameters.
    func encode(
        into computeEncoder: MTLComputeCommandEncoder,
        isReady: Bool = true,
        configure: (MTLComputeCommandEncoder, MTLComputePipelineState) -> Void = { _, _ in }
    ) throws {
        reportSetupProblemsIfNeeded()
        guard isReady, let pipeline = updatePipeline else { return }
        computeEncoder.setComputePipelineState(pipeline)
        // Satin snapshots read-only uniforms per bind, and throws
        // `GPUError.allocationFailed` if it can't copy them.
        try bindUniforms(computeEncoder)
        bindAllBuffers(computeEncoder)
        bindAllTextures(computeEncoder)
        applyAdditionalBindings(computeEncoder)
        configure(computeEncoder, pipeline)
        preCompute?(computeEncoder, 0)
        dispatchThreads(computeEncoder: computeEncoder, pipeline: pipeline, iteration: 0)
    }

    /// Single-dispatch convenience: makes its own compute encoder, advances the
    /// uniform ring via `update()`, encodes through ``encode(into:isReady:configure:)``,
    /// and ends the encoder — also when the encode throws, so the command buffer
    /// is never left with an open encoder.
    func encodeIfReady(_ commandBuffer: MTLCommandBuffer, isReady: Bool, configure: (MTLComputeCommandEncoder, MTLComputePipelineState) -> Void = { _, _ in }) throws {
        reportSetupProblemsIfNeeded()
        guard isReady, updatePipeline != nil else { return }
        let made = passTimer?.makeComputeEncoder(commandBuffer, label: label)
            ?? commandBuffer.makeComputeCommandEncoder()
        guard let computeEncoder = made else { return }

        defer { computeEncoder.endEncoding() }
        update()
        computeEncoder.label = label
        try encode(into: computeEncoder, isReady: isReady, configure: configure)
    }

    private func bindAllBuffers(_ computeEncoder: MTLComputeCommandEncoder) {
        guard let shader else { return }
        for index in shader.bufferBindingIsUsed {
            if let uniformBuffer = computeUniformBuffers[index] {
                computeEncoder.setBuffer(uniformBuffer.buffer, offset: uniformBuffer.offset, index: index.rawValue)
            } else if let structBuffer = computeStructBuffers[index] {
                computeEncoder.setBuffer(structBuffer.buffer, offset: structBuffer.offset, index: index.rawValue)
            } else if let buffer = computeBuffers[index] {
                computeEncoder.setBuffer(buffer, offset: 0, index: index.rawValue)
            }
        }
    }

    private func bindAllTextures(_ computeEncoder: MTLComputeCommandEncoder) {
        guard let shader else { return }
        for index in shader.textureBindingIsUsed {
            if let texture = computeTextures[index] {
                computeEncoder.setTexture(texture, index: index.rawValue)
            }
        }
    }
}
