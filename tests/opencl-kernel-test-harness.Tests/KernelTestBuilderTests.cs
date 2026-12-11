using System.Diagnostics;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelTestBuilderTests
{
    private const string Saxpy = """
        __kernel void saxpy(__global const float* x, __global float* y, const float a)
        {
            size_t i = get_global_id(0);
            y[i] = a * x[i] + y[i];
        }
        """;

    private static void SaxpyRef(WorkItem item, KernelArgs args)
    {
        var y = args.Buffer<float>(1);
        y[item.X] = (args.Scalar<float>(2) * args.Buffer<float>(0)[item.X]) + y[item.X];
    }

    private static KernelArg[] SaxpyArgs(int n) =>
    [
        BufferArg.In(Enumerable.Range(0, n).Select(i => i * 0.5f).ToArray(), "x"),
        BufferArg.InOut(Enumerable.Range(0, n).Select(i => 1f + i).ToArray(), "y"),
        ScalarArg.Of(2f),
    ];

    [Fact]
    public void MatchingRunners_Pass()
    {
        using var underTest = new ReferenceRunner(SaxpyRef);
        var reports = KernelTest.For(Saxpy).WithArgs(SaxpyArgs(256)).Range(256).On(underTest).ShouldMatch(SaxpyRef);
        var r = Assert.Single(reports);
        Assert.True(r.IsMatch);
        Assert.Equal("y", r.BufferName);
    }

    [Fact]
    public void DivergentRunner_FailsWithMismatchReport()
    {
        using var buggy = new ReferenceRunner((item, args) =>
        {
            SaxpyRef(item, args);
            if (item.X >= 200)
            {
                args.Buffer<float>(1)[item.X] += 1f;
            }
        });

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(256)).Range(256).On(buggy).ReportFirst(2).ShouldMatch(SaxpyRef));

        Assert.Contains("'saxpy'", ex.Message);
        Assert.Contains("56 of 256 elements differ", ex.Message);
        var report = Assert.Single(ex.Reports);
        Assert.Equal([200L, 201L], report.FirstMismatches.Select(m => m.Index));
    }

    [Fact]
    public void PerBufferTolerance_OverridesDefault()
    {
        using var noisy = new ReferenceRunner((item, args) =>
        {
            SaxpyRef(item, args);
            var y = args.Buffer<float>(1);
            y[item.X] = MathF.BitIncrement(y[item.X]);
        });

        var builder = KernelTest.For(Saxpy).WithArgs(SaxpyArgs(64)).Range(64).On(noisy);
        Assert.Throws<KernelTestFailedException>(() => builder.ShouldMatch(SaxpyRef));
        builder.WithTolerance(1, Tolerance.Ulps(1));
        Assert.True(builder.ShouldMatch(SaxpyRef)[0].IsMatch);
    }

    [Fact]
    public void ToleranceForInputBuffer_IsRejected()
    {
        using var device = new ReferenceRunner(SaxpyRef);
        var ex = Assert.Throws<InvalidOperationException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).WithTolerance(0, Tolerance.Ulps(1)).Range(8).On(device).ShouldMatch(SaxpyRef));
        Assert.Contains("argument 0 ('x')", ex.Message);
        Assert.Contains("not an output buffer", ex.Message);
    }

    [Fact]
    public void ToleranceIndexOutOfRange_IsRejected()
    {
        using var device = new ReferenceRunner(SaxpyRef);
        var high = Assert.Throws<InvalidOperationException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).WithTolerance(3, Tolerance.Ulps(1)).Range(8).On(device).ShouldMatch(SaxpyRef));
        Assert.Contains("3 arguments", high.Message);

        var negative = Assert.Throws<InvalidOperationException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).WithTolerance(-1, Tolerance.Ulps(1)).Range(8).On(device).ShouldMatch(SaxpyRef));
        Assert.Contains("3 arguments", negative.Message);
    }

    [Fact]
    public void ToleranceBeforeArgs_IsValidatedAtRun()
    {
        using var noisy = new ReferenceRunner((item, args) =>
        {
            SaxpyRef(item, args);
            var y = args.Buffer<float>(1);
            y[item.X] = MathF.BitIncrement(y[item.X]);
        });

        var reports = KernelTest.For(Saxpy).WithTolerance(1, Tolerance.Ulps(1)).WithArgs(SaxpyArgs(64)).Range(64).On(noisy).ShouldMatch(SaxpyRef);
        Assert.True(Assert.Single(reports).IsMatch);
    }

    [Fact]
    public void NullArgument_IsRejected()
    {
        Assert.Throws<ArgumentException>(() => KernelTest.For(Saxpy).WithArgs(BufferArg.Out<float>(4), null!));
    }

    [Fact]
    public void RunnerMissingOutput_BecomesTestFailure()
    {
        using var incomplete = new MissingOutputRunner();
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).Range(8).On(incomplete).ShouldMatch(SaxpyRef));
        Assert.Contains("returned no output for argument 1 ('y')", ex.Message);
        Assert.Empty(ex.Reports);
    }

    private sealed class MissingOutputRunner : KernelRunner
    {
        public override string Description => "fake";

        protected override KernelRunResult RunCore(KernelSpec spec, NDRange range) =>
            new("fake", new Dictionary<int, Array>());
    }

    [Fact]
    public void RunnerException_BecomesTestFailure()
    {
        using var crashing = new ReferenceRunner((item, args) => args.Buffer<float>(1)[item.X + 1000] = 0);
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).Range(8).On(crashing).ShouldMatch(SaxpyRef));
        Assert.Contains("device runner", ex.Message);
    }

    [Fact]
    public void ParallelReferenceCrash_BecomesTestFailure()
    {
        using var underTest = new ReferenceRunner(SaxpyRef);
        using var reference = new ReferenceRunner((item, args) => throw new OverflowException()) { Parallel = true };
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).Range(8).On(underTest).ShouldMatch(reference));
        Assert.Contains("reference runner", ex.Message);
        Assert.Contains("work-item", ex.Message);
    }

    [Fact]
    public void MisconfiguredBuilder_ThrowsBeforeRunning()
    {
        Assert.Throws<InvalidOperationException>(() => KernelTest.For(Saxpy).WithArgs(SaxpyArgs(8)).ShouldMatch(SaxpyRef));
        Assert.Throws<InvalidOperationException>(() =>
            KernelTest.For(Saxpy).WithArgs(BufferArg.In(new float[8])).Range(8).ShouldMatch(SaxpyRef));
        Assert.Throws<InvalidOperationException>(() => KernelTest.For("float f() { return 0; }").BuildSpec());
    }

    [Fact]
    public void Timeout_StopsReferenceBetweenWorkItems()
    {
        // Each work-item blocks for 1 ms, so 100 000 work-items would take about 100 s without a deadline.
        WorkItemKernel slowReference = (item, args) =>
        {
            Thread.Sleep(1);
            SaxpyRef(item, args);
        };

        using var device = new ReferenceRunner(SaxpyRef);
        var builder = KernelTest.For(Saxpy).WithArgs(SaxpyArgs(100_000)).Range(100_000).On(device).Timeout(TimeSpan.FromMilliseconds(100));
        var watch = Stopwatch.StartNew();
        var ex = Assert.Throws<KernelTestFailedException>(() => builder.ShouldMatch(slowReference));
        watch.Stop();

        Assert.Contains("reference runner (reference (C#)) did not finish within 100 ms", ex.Message);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(1), $"Timed-out run took {watch.Elapsed}.");
    }

    [Fact]
    public void Timeout_RejectsNonPositiveDuration()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => KernelTest.For(Saxpy).Timeout(TimeSpan.Zero));
        Assert.Throws<ArgumentOutOfRangeException>(() => KernelTest.For(Saxpy).Timeout(TimeSpan.FromMilliseconds(-1)));
    }

    [Fact]
    public void BuildSpec_CarriesDefinesOptionsAndEntry()
    {
        var spec = KernelTest.For(Saxpy).Entry("saxpy").Define("N", "4").BuildOptions("-cl-mad-enable").SourceName("s.cl").BuildSpec();
        Assert.Equal("saxpy", spec.EntryPoint);
        Assert.Equal("-cl-mad-enable", spec.BuildOptions);
        Assert.StartsWith("#define N 4\n", spec.BuildProgramText());
        Assert.Equal("s.cl", spec.SourceName);
    }

    [Fact]
    public void UnsupportedOutputType_FailsBeforeAnyRunnerStarts()
    {
        using var counting = new CountingRunner();
        var builder = KernelTest.For(Saxpy)
            .WithArgs(BufferArg.In(new char[8], "src"), BufferArg.Out<char>(8))
            .Range(8)
            .On(counting);

        var ex = Assert.Throws<InvalidOperationException>(() => builder.ShouldMatch(counting));

        Assert.Equal(0, counting.Runs);
        Assert.Contains("argument 1", ex.Message);
        Assert.Contains("Char", ex.Message);
    }

    [Fact]
    public void UnsupportedInputType_IsStillAllowed()
    {
        using var device = new ReferenceRunner(WriteOneToOutput);
        var reports = KernelTest.For(Saxpy)
            .WithArgs(BufferArg.In(new char[4]), BufferArg.Out<int>(4))
            .Range(4)
            .On(device)
            .ShouldMatch(WriteOneToOutput);

        Assert.True(Assert.Single(reports).IsMatch);
    }

    [Fact]
    public void EnumOutput_IsRejected()
    {
        using var counting = new CountingRunner();
        var ex = Assert.Throws<InvalidOperationException>(() =>
            KernelTest.For(Saxpy).WithArgs(BufferArg.Out<Color>(4, "colors")).Range(4).On(counting).ShouldMatch(counting));

        Assert.Equal(0, counting.Runs);
        Assert.Contains("colors (argument 0)", ex.Message);
        Assert.Contains("Color", ex.Message);
    }

    [Theory]
    [InlineData(typeof(float))]
    [InlineData(typeof(double))]
    [InlineData(typeof(Half))]
    [InlineData(typeof(sbyte))]
    [InlineData(typeof(byte))]
    [InlineData(typeof(short))]
    [InlineData(typeof(ushort))]
    [InlineData(typeof(int))]
    [InlineData(typeof(uint))]
    [InlineData(typeof(long))]
    [InlineData(typeof(ulong))]
    public void AllSupportedTypes_AreAccepted(Type type)
    {
        Assert.True(BufferComparer.IsSupportedElementType(type));
    }

    private enum Color : byte
    {
        Red,
    }

    private static void WriteOneToOutput(WorkItem item, KernelArgs args) => args.Buffer<int>(1)[item.X] = 1;

    private sealed class CountingRunner : KernelRunner
    {
        public int Runs { get; private set; }

        public override string Description => "counting";

        protected override KernelRunResult RunCore(KernelSpec spec, NDRange range)
        {
            Runs++;
            return new("counting", new Dictionary<int, Array>());
        }
    }
}
