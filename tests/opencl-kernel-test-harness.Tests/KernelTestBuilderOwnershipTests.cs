using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelTestBuilderOwnershipTests
{
    private const string Source = """
        __kernel void fill(__global float* y)
        {
            size_t i = get_global_id(0);
            y[i] = (float)i;
        }
        """;

    private static void FillRef(WorkItem item, KernelArgs args) => args.Buffer<float>(0)[item.X] = item.X;

    private static KernelArg[] FillArgs(int n) => [BufferArg.Out<float>(n, "y")];

    [Fact]
    public void OnRunner_IsNotDisposedByShouldMatch()
    {
        using var device = new TrackingRunner(new ReferenceRunner(FillRef));

        var reports = KernelTest.For(Source).WithArgs(FillArgs(8)).Range(8).On(device).ShouldMatch(FillRef);

        Assert.True(Assert.Single(reports).IsMatch);
        Assert.Equal(0, device.DisposeCount);

        var spec = KernelTest.For(Source).WithArgs(FillArgs(8)).BuildSpec();
        var result = device.Run(spec, NDRange.Of(8));
        Assert.Equal(8, result.Buffer<float>(0).Length);
        Assert.Equal(0, device.DisposeCount);
    }

    [Fact]
    public void ReferenceRunnerOverload_IsCallerOwned()
    {
        using var device = new TrackingRunner(new ReferenceRunner(FillRef));
        using var reference = new TrackingRunner(new ReferenceRunner(FillRef));

        var reports = KernelTest.For(Source).WithArgs(FillArgs(8)).Range(8).On(device).ShouldMatch(reference);

        Assert.True(Assert.Single(reports).IsMatch);
        Assert.Equal(1, reference.RunCount);
        Assert.Equal(0, reference.DisposeCount);
    }

    [Fact]
    public void ShouldMatch_CanBeCalledTwice_WithSameResult()
    {
        using var device = new ReferenceRunner(FillRef);
        var builder = KernelTest.For(Source).WithArgs(FillArgs(16)).Range(16).On(device);

        var first = builder.ShouldMatch(FillRef);
        var second = builder.ShouldMatch(FillRef);

        Assert.Equal(first.Count, second.Count);
        Assert.Equal(first.Select(r => r.MismatchCount), second.Select(r => r.MismatchCount));
        Assert.Equal(first.Select(r => r.ComparedCount), second.Select(r => r.ComparedCount));
    }

    [Fact]
    public void Reports_AreOrderedByArgumentIndex()
    {
        KernelArg[] args =
        [
            BufferArg.In(new float[4]),
            BufferArg.Out<int>(4),
            BufferArg.Out<float>(4),
            BufferArg.InOut(new float[4]),
        ];
        WorkItemKernel reference = (item, kargs) =>
        {
            kargs.Buffer<int>(1)[item.X] = (int)item.X;
            kargs.Buffer<float>(2)[item.X] = item.X;
            kargs.Buffer<float>(3)[item.X] = item.X;
        };
        using var device = new ReferenceRunner(reference);

        var reports = KernelTest.For(Source).WithArgs(args).Range(4).On(device).ShouldMatch(reference);

        Assert.Equal(["arg1", "arg2", "arg3"], reports.Select(r => r.BufferName));
    }

    [Fact]
    public void TwoFailingBuffers_AreBothInMessageAndReports()
    {
        KernelArg[] args =
        [
            BufferArg.Out<float>(4, "a"),
            BufferArg.Out<float>(4, "b"),
        ];
        using var device = new ReferenceRunner((item, kargs) =>
        {
            kargs.Buffer<float>(0)[item.X] = 2f;
            kargs.Buffer<float>(1)[item.X] = 2f;
        });

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Source).WithArgs(args).Range(4).On(device).ShouldMatch(FillRef));

        Assert.Contains("Buffer 'a'", ex.Message);
        Assert.Contains("Buffer 'b'", ex.Message);
        Assert.Equal(2, ex.Reports.Count);
    }

    [Fact]
    public void ReportFirstZero_StillFails()
    {
        using var device = new ReferenceRunner((item, kargs) => kargs.Buffer<float>(0)[item.X] = -1f);

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Source).WithArgs(FillArgs(4)).Range(4).ReportFirst(0).On(device).ShouldMatch(FillRef));

        var report = Assert.Single(ex.Reports);
        Assert.Equal(4, report.MismatchCount);
        Assert.Empty(report.FirstMismatches);
    }

    [Fact]
    public void ArgsArrayMutatedAfterWithArgs_DoesNotChangeTest()
    {
        var arr = new KernelArg[] { BufferArg.InOut(new float[4], "y") };
        var builder = KernelTest.For(Source).WithArgs(arr).Range(4);

        arr[0] = BufferArg.Out<float>(4, "replaced");

        using var device = new ReferenceRunner(FillRef);
        var reports = builder.On(device).ShouldMatch(FillRef);
        Assert.Equal("y", Assert.Single(reports).BufferName);
    }

    /// <summary>Forwards to an inner runner and counts runs and disposals.</summary>
    private sealed class TrackingRunner : KernelRunner
    {
        private readonly KernelRunner _inner;

        public TrackingRunner(KernelRunner inner)
        {
            _inner = inner;
        }

        public int RunCount { get; private set; }

        public int DisposeCount { get; private set; }

        public override string Description => _inner.Description;

        protected override KernelRunResult RunCore(KernelSpec spec, NDRange range) => RunCore(spec, range, CancellationToken.None);

        protected override KernelRunResult RunCore(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
        {
            RunCount++;
            return _inner.Run(spec, range, cancellationToken);
        }

        protected override void Dispose(bool disposing)
        {
            DisposeCount++;
            _inner.Dispose();
            base.Dispose(disposing);
        }
    }
}
