import Foundation

/// A non-fatal setup/usage problem the rasteriser detected. The rasteriser
/// renders what it can; diagnostics tell you what silently isn't working.
///
/// The failure modes this channel exists for — a kernel-name mismatch, a shader
/// that failed to compile, a uniform name that doesn't match the kernel's
/// parameter — all present as a black screen or a dead knob with no other
/// signal. Read ``PointRasteriser/diagnostics`` after the first frame (or hook
/// ``PointRasteriser/onDiagnostic``) instead of guessing.
public struct PointRasteriserDiagnostic: Sendable, Hashable, CustomStringConvertible {
    public enum Severity: Sendable, Hashable {
        /// Something is degraded but the frame still renders (e.g. LOD capacity
        /// overflow dropping points).
        case warning
        /// Something is broken: the affected pass contributes nothing.
        case error
    }

    public let severity: Severity
    /// Which pass/component raised it, e.g. "DepthPass", "DisplacementPass".
    public let pass: String
    public let message: String

    public init(severity: Severity, pass: String, message: String) {
        self.severity = severity
        self.pass = pass
        self.message = message
    }

    public var description: String { "[\(pass)] \(message)" }
}

/// How a pass/component hands a diagnostic back to the rasteriser that owns it.
/// Injected at construction (see ``PointRasteriser``), captured weakly, so a
/// pass never has to know the rasteriser type.
typealias PointRasteriserDiagnosticSink = (PointRasteriserDiagnostic) -> Void

/// Why a sketch-driven compute pass (``DisplacementPass`` / ``TintPass``, which
/// both alias this as `PassError`) has no working pipeline. Surfaced as the
/// pass's `lastError`, and as the message of the `.error` diagnostic it reports
/// to its rasteriser.
///
/// The four cases are the four distinct things that can go wrong between "here
/// is a kernel URL" and "here is a pipeline", and they call for different fixes:
/// a bad path, bad MSL, a name mismatch, and a function Metal won't accept.
public enum PointRasteriserPassError: LocalizedError, CustomStringConvertible {
    /// The kernel file (or one of its `#include`s) could not be read — usually a
    /// path that doesn't exist, or a resource that wasn't copied into the bundle.
    case sourceUnavailable(url: URL, underlying: Error)
    /// The MSL failed to compile (preamble + your kernel source). The common one
    /// during live reload: a syntax/type error in the edit you just saved.
    case compilationFailed(underlying: Error)
    /// The source compiled but declares no `kernel void <name>` — a typo in
    /// `kernelName:`, or in the kernel's own declaration.
    case kernelNotFound(name: String, file: String)
    /// The function exists but Metal refused to build a compute pipeline from it.
    case pipelineCreationFailed(name: String, underlying: Error)

    public var errorDescription: String? {
        switch self {
        case let .sourceUnavailable(url, underlying):
            return "kernel source could not be read from \(url.path) — \(underlying.localizedDescription)"
        case let .compilationFailed(underlying):
            return "kernel source failed to compile — \(underlying.localizedDescription)"
        case let .kernelNotFound(name, file):
            return "kernel '\(name)' not found in \(file) — check the kernelName: argument against the `kernel void` declaration."
        case let .pipelineCreationFailed(name, underlying):
            return "compute pipeline for kernel '\(name)' could not be created — \(underlying.localizedDescription)"
        }
    }

    public var description: String { errorDescription ?? "unknown pass error" }
}
