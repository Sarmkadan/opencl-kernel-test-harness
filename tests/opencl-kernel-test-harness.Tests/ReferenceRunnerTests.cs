using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class ReferenceRunnerTests
{
    [Fact]
    public void ExecutesOncePerWorkItem_AndLeavesInputsUntouched()
    {
        var input = Enumerable.Range(0, 16).Select(i => (float)i).ToArray();
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.In(input), BufferArg.Out<float>(16), ScalarArg.Of(3f)]);
        using var runner = new ReferenceRunner((item, args) =>
            args.Buffer<float>(1)[item.X] = args.Buffer<float>(0)[item.X] * args.Scalar<float>(2));

        var result = runner.Run(spec, NDRange.Of(16));

        Assert.Equal(input.Select(v => v * 3), result.Buffer<float>(1));
        Assert.Equal(15f, input[15]);
        Assert.False(result.Outputs.ContainsKey(0));
    }

    [Fact]
    public void TwoDimensionalRange_ExposesIdsAndGroups()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<long>(8 * 4)]);
        using var runner = new ReferenceRunner((item, args) =>
            args.Buffer<long>(0)[item.LinearId] = (item.GroupId(0) * 100) + (item.LocalId(1) * 10) + item.WorkDim);

        var result = runner.Run(spec, NDRange.Of(8, 4).WithLocal(4, 2)).Buffer<long>(0);

        // x = 5, y = 3 -> group(0) = 1, local(1) = 1
        Assert.Equal(100 + 10 + 2, result[(3 * 8) + 5]);
        Assert.Equal(2, result[0]);
    }

    [Fact]
    public void ParallelExecution_MatchesSequential()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(10_000)]);
        WorkItemKernel k = (item, args) => args.Buffer<int>(0)[item.X] = item.X * item.X % 977;
        using var seq = new ReferenceRunner(k);
        using var par = new ReferenceRunner(k) { Parallel = true };
        Assert.Equal(seq.Run(spec, NDRange.Of(10_000)).Buffer<int>(0), par.Run(spec, NDRange.Of(10_000)).Buffer<int>(0));
    }

    [Fact]
    public void CancelledToken_StopsBeforeNextWorkItem()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(8)]);
        var executed = 0;
        using var cts = new CancellationTokenSource();
        using var runner = new ReferenceRunner((item, args) =>
        {
            executed++;
            cts.Cancel();
            args.Buffer<int>(0)[item.X] = 1;
        });

        Assert.Throws<OperationCanceledException>(() => runner.Run(spec, NDRange.Of(8), cts.Token));
        Assert.Equal(1, executed);
    }

    [Fact]
    public void WrongArgumentKind_GivesDescriptiveError()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [ScalarArg.Of(1), BufferArg.Out<int>(1)]);
        using var runner = new ReferenceRunner((_, args) => args.Buffer<int>(0)[0] = 1);
        var ex = Assert.Throws<ReferenceKernelException>(() => runner.Run(spec, NDRange.Of(1)));
        Assert.Contains("scalar of Int32", ex.InnerException!.Message);
    }

    [Fact]
    public void SequentialFailure_ReportsWorkItem()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(16)]);
        using var runner = new ReferenceRunner((item, args) =>
        {
            if (item.GlobalId(0) == 2 && item.GlobalId(1) == 1)
            {
                throw new DivideByZeroException();
            }

            args.Buffer<int>(0)[item.LinearId] = 1;
        });

        var ex = Assert.Throws<ReferenceKernelException>(() => runner.Run(spec, NDRange.Of(4, 4)));
        Assert.Equal(2, ex.X);
        Assert.Equal(1, ex.Y);
        Assert.Equal(0, ex.Z);
        Assert.Equal(6, ex.LinearId);
        Assert.IsType<DivideByZeroException>(ex.InnerException);
        Assert.Contains("(2, 1, 0)", ex.Message);
    }

    [Fact]
    public void ParallelFailure_IsNotAggregate_AndPicksLowestIndex()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(10_000)]);
        using var runner = new ReferenceRunner((item, args) =>
        {
            if (item.LinearId >= 5000)
            {
                throw new InvalidOperationException("boom");
            }

            args.Buffer<int>(0)[item.LinearId] = 1;
        })
        { Parallel = true };

        for (var attempt = 0; attempt < 20; attempt++)
        {
            var ex = Assert.Throws<ReferenceKernelException>(() => runner.Run(spec, NDRange.Of(10_000)));
            Assert.Equal(5000, ex.LinearId);
        }
    }

    [Fact]
    public void OperationCanceled_IsNotWrapped()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(4)]);
        using var runner = new ReferenceRunner((_, _) => throw new OperationCanceledException());
        Assert.Throws<OperationCanceledException>(() => runner.Run(spec, NDRange.Of(4)));
    }

    [Fact]
    public void WritingToReadOnlyBuffer_Throws()
    {
        using var runner = new ReferenceRunner((_, args) => args.Buffer<float>(0)[0] = 9);
        var data = new float[] { 1f, 2f };

        var unnamed = new KernelSpec("kernel void k() {}", "k", [BufferArg.In(data), BufferArg.Out<float>(2)]);
        var ex = Assert.Throws<InvalidOperationException>(() => runner.Run(unnamed, NDRange.Of(2)));
        Assert.Contains("read-only buffer arg0", ex.Message);

        var named = new KernelSpec("kernel void k() {}", "k", [BufferArg.In(data, "x"), BufferArg.Out<float>(2)]);
        ex = Assert.Throws<InvalidOperationException>(() => runner.Run(named, NDRange.Of(2)));
        Assert.Contains("read-only buffer x", ex.Message);
    }

    [Fact]
    public void ReadingReadOnlyBuffer_DoesNotThrow()
    {
        var input = new float[] { 1f, 2f, 3f, 4f };
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.In(input), BufferArg.Out<float>(4)]);
        using var runner = new ReferenceRunner((item, args) => args.Buffer<float>(1)[item.X] = args.Buffer<float>(0)[item.X] * 2);

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.Equal(input.Select(v => v * 2), result.Buffer<float>(1));
    }

    [Fact]
    public void NaNInput_IsNotFlaggedAsModified()
    {
        var input = new[] { float.NaN, -0f, 1f };
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.In(input), BufferArg.Out<float>(3)]);
        using var runner = new ReferenceRunner((item, args) => args.Buffer<float>(1)[item.X] = args.Buffer<float>(0)[item.X]);

        var result = runner.Run(spec, NDRange.Of(3));

        Assert.True(float.IsNaN(result.Buffer<float>(1)[0]));
    }

    [Fact]
    public void WritingToReadOnlyBuffer_ThroughBuilder_FailsOnReferenceRunner()
    {
        const string source = "__kernel void k(__global const float* x, __global float* y) { y[get_global_id(0)] = x[get_global_id(0)]; }";
        var data = new float[] { 1f, 2f };
        KernelArg[] args = [BufferArg.In(data, "x"), BufferArg.Out<float>(2, "y")];
        // The reference runs first and throws, so this stand-in device runner is never executed.
        using var standIn = new ReferenceRunner((item, a) => a.Buffer<float>(1)[item.X] = a.Buffer<float>(0)[item.X]);

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(source).WithArgs(args).Range(2).On(standIn)
                .ShouldMatch((_, a) => a.Buffer<float>(0)[0] = 9));

        Assert.Contains("reference runner", ex.Message);
        Assert.DoesNotContain("device runner", ex.Message);
    }
}
