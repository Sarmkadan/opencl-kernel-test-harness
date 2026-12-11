using System.Diagnostics;
using System.Text;

namespace OpenClKernelTestHarness;

/// <summary>
/// Entry point of the fluent API:
/// <c>KernelTest.For(source).WithArgs(...).Range(1024).ShouldMatch(reference)</c>.
/// </summary>
public static class KernelTest
{
    /// <summary>Starts a test for the given OpenCL C source.</summary>
    public static KernelTestBuilder For(string source) => new(source);
}

/// <summary>
/// Fluent builder that runs a kernel on a device and on a C# reference, then compares output buffers.
/// </summary>
public sealed class KernelTestBuilder
{
    private readonly string _source;
    private readonly Dictionary<string, string> _defines = new(StringComparer.Ordinal);
    private readonly Dictionary<int, Tolerance> _perBuffer = new();
    private string? _entryPoint;
    private KernelArg[] _args = [];
    private NDRange? _range;
    private Tolerance _tolerance = Tolerance.Exact;
    private string _buildOptions = string.Empty;
    private string _sourceName = "kernel.cl";
    private int _maxReported = BufferComparer.DefaultMaxReported;
    private KernelRunner? _runner;
    private TimeSpan? _timeout;

    internal KernelTestBuilder(string source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        _source = source;
    }

    /// <summary>Selects the kernel function. When omitted, the first kernel in the source is used.</summary>
    public KernelTestBuilder Entry(string entryPoint)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(entryPoint);
        _entryPoint = entryPoint;
        return this;
    }

    /// <summary>Sets the positional kernel arguments.</summary>
    public KernelTestBuilder WithArgs(params KernelArg[] args)
    {
        ArgumentNullException.ThrowIfNull(args);
        for (var i = 0; i < args.Length; i++)
        {
            if (args[i] is null)
            {
                throw new ArgumentException($"Argument {i + 1} is null.", nameof(args));
            }
        }

        _args = (KernelArg[])args.Clone();
        return this;
    }

    /// <summary>Sets a 1D range.</summary>
    public KernelTestBuilder Range(long globalSize) => Range(NDRange.Of(globalSize));

    /// <summary>Sets an arbitrary range.</summary>
    public KernelTestBuilder Range(NDRange range)
    {
        ArgumentNullException.ThrowIfNull(range);
        _range = range;
        return this;
    }

    /// <summary>Sets the default tolerance applied to every output buffer.</summary>
    public KernelTestBuilder WithTolerance(Tolerance tolerance)
    {
        ArgumentNullException.ThrowIfNull(tolerance);
        _tolerance = tolerance;
        return this;
    }

    /// <summary>Overrides the tolerance of a single output buffer.</summary>
    public KernelTestBuilder WithTolerance(int argIndex, Tolerance tolerance)
    {
        ArgumentNullException.ThrowIfNull(tolerance);
        _perBuffer[argIndex] = tolerance;
        return this;
    }

    /// <summary>Adds a preprocessor define. Diagnostics are mapped back to user lines regardless.</summary>
    public KernelTestBuilder Define(string name, string value = "1")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        KernelSpec.ValidateDefine(name, value);
        _defines[name] = value;
        return this;
    }

    /// <summary>Sets <c>clBuildProgram</c> options such as <c>-cl-fast-relaxed-math</c>.</summary>
    public KernelTestBuilder BuildOptions(string options)
    {
        _buildOptions = options ?? string.Empty;
        return this;
    }

    /// <summary>Sets the name used for the source in compile diagnostics.</summary>
    public KernelTestBuilder SourceName(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        _sourceName = name;
        return this;
    }

    /// <summary>Sets how many divergent indices are listed per buffer.</summary>
    public KernelTestBuilder ReportFirst(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        _maxReported = count;
        return this;
    }

    /// <summary>Uses a specific runner under test instead of the default OpenCL device. The caller keeps ownership.</summary>
    public KernelTestBuilder On(KernelRunner runner)
    {
        ArgumentNullException.ThrowIfNull(runner);
        _runner = runner;
        return this;
    }

    /// <summary>
    /// Limits how long each runner (reference and device, separately) may spend on one run. When the limit passes,
    /// the run throws <see cref="KernelTestFailedException"/> naming the runner and the elapsed time. A reference
    /// delegate is only stopped between work-items, so one work-item that never returns still blocks the test.
    /// A device still busy at the deadline is marked faulted and its context may be unusable afterwards.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="timeout"/> is zero or negative.</exception>
    public KernelTestBuilder Timeout(TimeSpan timeout)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(timeout, TimeSpan.Zero);
        _timeout = timeout;
        return this;
    }

    /// <summary>Builds the <see cref="KernelSpec"/> described by this builder.</summary>
    public KernelSpec BuildSpec()
    {
        var entry = _entryPoint ?? KernelSpec.DetectEntryPoint(_source)
            ?? throw new InvalidOperationException("No __kernel function found in the source; call Entry(name).");
        return new KernelSpec(_source, entry, _args)
        {
            Defines = new Dictionary<string, string>(_defines),
            BuildOptions = _buildOptions,
            SourceName = _sourceName,
        };
    }

    /// <summary>
    /// Runs the kernel on the runner under test and the reference, compares all output buffers and throws
    /// <see cref="KernelTestFailedException"/> on divergence, build failure or runner failure.
    /// Throws <see cref="OpenClUnavailableException"/> when no runner was given and no OpenCL device exists.
    /// </summary>
    public IReadOnlyList<MismatchReport> ShouldMatch(WorkItemKernel reference)
    {
        ArgumentNullException.ThrowIfNull(reference);
        using var referenceRunner = new ReferenceRunner(reference);
        return ShouldMatch(referenceRunner);
    }

    /// <summary>Same as <see cref="ShouldMatch(WorkItemKernel)"/> with an arbitrary reference runner.</summary>
    public IReadOnlyList<MismatchReport> ShouldMatch(KernelRunner reference)
    {
        ArgumentNullException.ThrowIfNull(reference);
        var range = _range ?? throw new InvalidOperationException("Call Range(...) before ShouldMatch.");
        if (!_args.Any(a => a.IsComparedOutput))
        {
            throw new InvalidOperationException("The kernel has no output buffers to compare; use BufferArg.Out or BufferArg.InOut.");
        }

        for (var i = 0; i < _args.Length; i++)
        {
            var arg = _args[i];
            if (arg.IsComparedOutput && !BufferComparer.IsSupportedElementType(arg.ElementType))
            {
                throw new InvalidOperationException($"Output buffer {arg.DisplayName(i)} (argument {i}) has element type {arg.ElementType.Name}, which cannot be compared; supported: float, double, Half, sbyte, byte, short, ushort, int, uint, long, ulong.");
            }
        }

        ValidatePerBufferTolerances();
        var spec = BuildSpec();
        var ownsRunner = _runner is null;
        var runner = _runner ?? OpenClRunner.Create();
        try
        {
            var effective = ResolveRange(runner, spec, range);
            var expected = Execute(reference, spec, effective, "reference", _timeout);
            var actual = Execute(runner, spec, effective, "device", _timeout);
            foreach (var index in actual.Outputs.Keys.OrderBy(i => i))
            {
                if (!expected.Outputs.ContainsKey(index))
                {
                    throw new KernelTestFailedException(
                        $"The device runner ({runner.Description}) returned output for argument {index} ('{spec.Args[index].DisplayName(index)}'), which the reference did not produce.",
                        []);
                }
            }

            var reports = new List<MismatchReport>();
            foreach (var (index, expectedBuffer) in expected.Outputs.OrderBy(kv => kv.Key))
            {
                var name = spec.Args[index].DisplayName(index);
                if (!actual.Outputs.TryGetValue(index, out var actualBuffer))
                {
                    throw new KernelTestFailedException(
                        $"The device runner ({runner.Description}) returned no output for argument {index} ('{name}').",
                        []);
                }

                var tolerance = _perBuffer.GetValueOrDefault(index, _tolerance);
                reports.Add(BufferComparer.Compare(expectedBuffer, actualBuffer, tolerance, _maxReported, name));
            }

            var failed = reports.Where(r => !r.IsMatch).ToList();
            if (failed.Count > 0)
            {
                var sb = new StringBuilder();
                sb.Append(System.Globalization.CultureInfo.InvariantCulture, $"Kernel '{spec.EntryPoint}' on {actual.Runner} diverged from {expected.Runner} over {range.TotalWorkItems} work-items:");
                foreach (var r in failed)
                {
                    sb.Append('\n').Append(r.Format());
                }

                throw new KernelTestFailedException(sb.ToString(), reports);
            }

            return reports;
        }
        finally
        {
            if (ownsRunner)
            {
                runner.Dispose();
            }
        }
    }

    private void ValidatePerBufferTolerances()
    {
        foreach (var index in _perBuffer.Keys.OrderBy(i => i))
        {
            if (index < 0 || index >= _args.Length)
            {
                throw new InvalidOperationException($"WithTolerance({index}, ...) refers to argument {index}, but the kernel has {_args.Length} arguments.");
            }

            if (!_args[index].IsComparedOutput)
            {
                throw new InvalidOperationException($"WithTolerance({index}, ...) refers to argument {index} ('{_args[index].DisplayName(index)}'), which is not an output buffer and is never compared.");
            }
        }
    }

    private static NDRange ResolveRange(KernelRunner runner, KernelSpec spec, NDRange range)
    {
        try
        {
            return runner.ResolveRange(spec, range);
        }
        catch (KernelBuildException ex)
        {
            throw new KernelTestFailedException(ex.Message, [], ex);
        }
        catch (Exception ex) when (ex is OpenClException or IndexOutOfRangeException or InvalidOperationException or ArgumentException)
        {
            throw new KernelTestFailedException($"The device runner ({runner.Description}) failed: {ex.Message}", [], ex);
        }
    }

    private static KernelRunResult Execute(KernelRunner runner, KernelSpec spec, NDRange range, string role, TimeSpan? timeout)
    {
        using var cts = timeout is { } limit ? new CancellationTokenSource(limit) : null;
        var token = cts?.Token ?? CancellationToken.None;
        var started = Stopwatch.GetTimestamp();
        try
        {
            return runner.Run(spec, range, token);
        }
        catch (KernelBuildException ex)
        {
            throw new KernelTestFailedException(ex.Message, [], ex);
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            throw new KernelTestFailedException(
                FormattableString.Invariant($"The {role} runner ({runner.Description}) did not finish within {timeout!.Value.TotalMilliseconds:F0} ms; gave up after {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms."),
                []);
        }
        catch (Exception ex) when (ex is OpenClException or IndexOutOfRangeException or InvalidOperationException or ArgumentException)
        {
            throw new KernelTestFailedException($"The {role} runner ({runner.Description}) failed: {ex.Message}", [], ex);
        }
    }
}
