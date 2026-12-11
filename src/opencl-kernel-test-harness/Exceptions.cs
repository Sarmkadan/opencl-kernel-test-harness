namespace OpenClKernelTestHarness;

/// <summary>
/// Thrown when a kernel fails to compile. Carries the raw build log and parsed diagnostics.
/// </summary>
public sealed class KernelBuildException : Exception
{
    /// <summary>Maximum number of parsed errors listed in <see cref="Exception.Message"/>; the rest are summarised as a count.</summary>
    public const int MaxErrorsInMessage = 20;

    /// <summary>Maximum number of characters of the raw log included in <see cref="Exception.Message"/> when no errors were parsed.</summary>
    public const int MaxRawLogCharsInMessage = 4000;

    /// <summary>Initializes a new instance of the <see cref="KernelBuildException"/> class.</summary>
    public KernelBuildException(KernelSpec spec, string buildLog, int errorCode)
        : base(BuildMessage(spec, buildLog, errorCode, out var diagnostics))
    {
        BuildLog = buildLog ?? string.Empty;
        ErrorCode = errorCode;
        Diagnostics = diagnostics;
    }

    /// <summary>Gets the raw compiler log.</summary>
    public string BuildLog { get; }

    /// <summary>Gets the OpenCL error code returned by the build.</summary>
    public int ErrorCode { get; }

    /// <summary>Gets the diagnostics mapped to the user's source.</summary>
    public IReadOnlyList<CompileDiagnostic> Diagnostics { get; }

    private static string BuildMessage(KernelSpec spec, string log, int code, out IReadOnlyList<CompileDiagnostic> diagnostics)
    {
        ArgumentNullException.ThrowIfNull(spec);
        log ??= string.Empty;
        diagnostics = BuildLogParser.Parse(log, spec);
        var errors = diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error).ToList();
        var header = $"Kernel '{spec.EntryPoint}' failed to build with {OpenClErrorNames.Describe(code)}.";
        if (errors.Count == 0)
        {
            if (string.IsNullOrWhiteSpace(log))
            {
                return header;
            }

            var trimmed = log.Trim();
            if (trimmed.Length <= MaxRawLogCharsInMessage)
            {
                return header + "\n" + trimmed;
            }

            return header + "\n" + trimmed[..MaxRawLogCharsInMessage]
                + $"\n... ({trimmed.Length - MaxRawLogCharsInMessage} more characters, see KernelBuildException.BuildLog)";
        }

        var lines = errors.Take(MaxErrorsInMessage).Select(d => d.Format(spec.SourceName)).ToList();
        if (errors.Count > MaxErrorsInMessage)
        {
            lines.Add($"... and {errors.Count - MaxErrorsInMessage} more errors (see KernelBuildException.BuildLog).");
        }

        return header + "\n" + string.Join("\n", lines);
    }
}

/// <summary>
/// Thrown when no usable OpenCL platform or device is present.
/// </summary>
public sealed class OpenClUnavailableException : Exception
{
    /// <summary>Initializes a new instance of the <see cref="OpenClUnavailableException"/> class.</summary>
    public OpenClUnavailableException(string message, Exception? inner = null)
        : base(message, inner)
    {
    }
}

/// <summary>
/// Thrown by an OpenCL API call that returned an error code.
/// </summary>
public sealed class OpenClException : Exception
{
    /// <summary>Initializes a new instance of the <see cref="OpenClException"/> class.</summary>
    public OpenClException(string operation, int errorCode)
        : base($"{operation} failed with {OpenClErrorNames.Describe(errorCode)}.")
    {
        Operation = operation;
        ErrorCode = errorCode;
    }

    /// <summary>Gets the failing API call.</summary>
    public string Operation { get; }

    /// <summary>Gets the OpenCL error code.</summary>
    public int ErrorCode { get; }
}

/// <summary>
/// Thrown when a kernel test does not pass: outputs diverge, the kernel fails to build, or a runner fails.
/// </summary>
public sealed class KernelTestFailedException : Exception
{
    /// <summary>Initializes a new instance of the <see cref="KernelTestFailedException"/> class.</summary>
    public KernelTestFailedException(string message, IReadOnlyList<MismatchReport> reports, Exception? inner = null)
        : base(message, inner)
    {
        Reports = reports;
    }

    /// <summary>Gets the per-buffer comparison reports (empty when the failure happened before comparison).</summary>
    public IReadOnlyList<MismatchReport> Reports { get; }
}

/// <summary>
/// Thrown by <see cref="ReferenceRunner"/> when the reference delegate throws for a work-item. Wraps the original exception
/// and identifies the failing work-item. In parallel runs it is the failure with the lowest linear id.
/// </summary>
public sealed class ReferenceKernelException : InvalidOperationException
{
    /// <summary>Initializes a new instance of the <see cref="ReferenceKernelException"/> class.</summary>
    public ReferenceKernelException(long linearId, long x, long y, long z, Exception inner)
        : base(FormattableString.Invariant($"Reference kernel threw {inner.GetType().Name} at work-item ({x}, {y}, {z}) [linear {linearId}]: {inner.Message}"), inner)
    {
        LinearId = linearId;
        X = x;
        Y = y;
        Z = z;
    }

    /// <summary>Gets the row-major index of the failing work-item over the whole range (x + y * sizeX + z * sizeX * sizeY).</summary>
    public long LinearId { get; }

    /// <summary>Gets the global x id of the failing work-item.</summary>
    public long X { get; }

    /// <summary>Gets the global y id of the failing work-item; 0 for one-dimensional ranges.</summary>
    public long Y { get; }

    /// <summary>Gets the global z id of the failing work-item; 0 for one- and two-dimensional ranges.</summary>
    public long Z { get; }
}
