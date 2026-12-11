namespace OpenClKernelTestHarness;

/// <summary>
/// A C# implementation of one work-item of a kernel.
/// </summary>
/// <param name="item">The work-item identity.</param>
/// <param name="args">The kernel arguments; buffers are shared across work-items of the run.</param>
public delegate void WorkItemKernel(WorkItem item, KernelArgs args);

/// <summary>
/// Runs a <see cref="WorkItemKernel"/> delegate once per work-item on the CPU, in row-major order.
/// The OpenCL source in the spec is ignored; only the arguments and range are used.
/// </summary>
public sealed class ReferenceRunner : KernelRunner
{
    private readonly WorkItemKernel _kernel;

    /// <summary>Initializes a new instance of the <see cref="ReferenceRunner"/> class.</summary>
    public ReferenceRunner(WorkItemKernel kernel)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        _kernel = kernel;
    }

    /// <summary>Gets or sets a value indicating whether work-items are executed with <see cref="Parallel.For(long, long, Action{long})"/>.</summary>
    public bool Parallel { get; init; }

    /// <inheritdoc />
    public override string Description => "reference (C#)";

    /// <inheritdoc />
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range) => RunCore(spec, range, CancellationToken.None);

    /// <summary>
    /// Checks <paramref name="cancellationToken"/> before every work-item. A delegate that never returns for a single
    /// work-item cannot be interrupted; it must return for the run to stop.
    /// </summary>
    /// <exception cref="OperationCanceledException">The token was cancelled before all work-items completed.</exception>
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
    {
        var values = CreateWorkingValues(spec);
        var args = new KernelArgs(spec.Args, values);
        var sx = range.Global[0];
        var sy = range.Dimensions > 1 ? range.Global[1] : 1;
        var total = range.TotalWorkItems;

        void Execute(long linear)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var x = linear % sx;
            var y = linear / sx % sy;
            var z = linear / (sx * sy);
            try
            {
                _kernel(new WorkItem(range, x, y, z), args);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                throw new ReferenceKernelException(linear, x, y, z, ex);
            }
        }

        if (Parallel)
        {
            ReferenceKernelException? first = null;
            var gate = new object();
            System.Threading.Tasks.Parallel.For(0L, total, new ParallelOptions { CancellationToken = cancellationToken }, (linear, state) =>
            {
                try
                {
                    Execute(linear);
                }
                catch (ReferenceKernelException ex)
                {
                    lock (gate)
                    {
                        if (first is null || ex.LinearId < first.LinearId)
                        {
                            first = ex;
                        }
                    }

                    // Lower iterations are still guaranteed to run, so the lowest failing work-item is always found.
                    state.Break();
                }
            });

            if (first is not null)
            {
                throw first;
            }
        }
        else
        {
            for (long i = 0; i < total; i++)
            {
                Execute(i);
            }
        }

        VerifyReadOnlyInputs(spec, values);
        return CollectResult(spec, values);
    }
}
