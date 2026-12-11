namespace OpenClKernelTestHarness;

/// <summary>
/// Executes a <see cref="KernelSpec"/> over an <see cref="NDRange"/> and returns the resulting output buffers.
/// </summary>
public abstract class KernelRunner : IDisposable
{
    /// <summary>Gets a human-readable description of where the kernel runs.</summary>
    public abstract string Description { get; }

    /// <summary>Runs the kernel. Input data in <paramref name="spec"/> is never mutated.</summary>
    public KernelRunResult Run(KernelSpec spec, NDRange range) => Run(spec, range, CancellationToken.None);

    /// <summary>
    /// Runs the kernel, stopping early once <paramref name="cancellationToken"/> is cancelled.
    /// Input data in <paramref name="spec"/> is never mutated.
    /// </summary>
    /// <remarks>Runners may report cancellation with their own exception type; see the concrete runner.</remarks>
    public KernelRunResult Run(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(range);
        return RunCore(spec, range, cancellationToken);
    }

    /// <summary>Runner-specific execution.</summary>
    protected abstract KernelRunResult RunCore(KernelSpec spec, NDRange range);

    /// <summary>
    /// Runner-specific execution that observes <paramref name="cancellationToken"/>. The default ignores the token
    /// and delegates to <see cref="RunCore(KernelSpec, NDRange)"/>; runners that can stop early override this.
    /// </summary>
    protected virtual KernelRunResult RunCore(KernelSpec spec, NDRange range, CancellationToken cancellationToken) => RunCore(spec, range);

    /// <summary>
    /// Returns the range this runner executes for <paramref name="range"/>. The default returns it unchanged. A runner
    /// that picks an implicit work-group size itself overrides this to fix that size, so other runners can use the same one.
    /// </summary>
    internal virtual NDRange ResolveRange(KernelSpec spec, NDRange range) => range;

    /// <inheritdoc />
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>Releases runner resources.</summary>
    protected virtual void Dispose(bool disposing)
    {
    }

    /// <summary>Creates the working values for every argument.</summary>
    protected static object[] CreateWorkingValues(KernelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return spec.Args.Select(a => a.CreateWorkingValue()).ToArray();
    }

    /// <summary>Collects output buffers into a result.</summary>
    protected KernelRunResult CollectResult(KernelSpec spec, object[] values)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(values);
        var outputs = new Dictionary<int, Array>();
        for (var i = 0; i < spec.Args.Count; i++)
        {
            if (spec.Args[i].IsComparedOutput)
            {
                outputs[i] = (Array)values[i];
            }
        }

        return new KernelRunResult(Description, outputs);
    }

    /// <summary>Verifies that no read-only buffer was modified by the run; reference runs can write into them by mistake.</summary>
    /// <exception cref="InvalidOperationException">A buffer declared <see cref="BufferAccess.ReadOnly"/> differs bitwise from its input.</exception>
    protected static void VerifyReadOnlyInputs(KernelSpec spec, object[] values)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(values);
        for (var i = 0; i < spec.Args.Count; i++)
        {
            if (!spec.Args[i].IsUnchanged(values[i]))
            {
                throw new InvalidOperationException($"Kernel wrote to read-only buffer {spec.Args[i].DisplayName(i)} (argument {i}); declare it with BufferArg.InOut if that is intended.");
            }
        }
    }
}

/// <summary>
/// Output buffers produced by one run, keyed by argument index.
/// </summary>
public sealed class KernelRunResult
{
    internal KernelRunResult(string runner, IReadOnlyDictionary<int, Array> outputs)
    {
        Runner = runner;
        Outputs = outputs;
    }

    /// <summary>Gets the description of the runner that produced the result.</summary>
    public string Runner { get; }

    /// <summary>Gets output buffers keyed by argument index.</summary>
    public IReadOnlyDictionary<int, Array> Outputs { get; }

    /// <summary>Returns output buffer <paramref name="index"/> as a typed array.</summary>
    public T[] Buffer<T>(int index) where T : unmanaged
    {
        if (!Outputs.TryGetValue(index, out var array))
        {
            throw new KeyNotFoundException($"Argument {index} is not an output buffer.");
        }

        return array is T[] typed && typed.GetType() == typeof(T[]) ? typed : throw new InvalidCastException($"Argument {index} holds {array.GetType().GetElementType()?.Name}, not {typeof(T).Name}.");
    }
}
