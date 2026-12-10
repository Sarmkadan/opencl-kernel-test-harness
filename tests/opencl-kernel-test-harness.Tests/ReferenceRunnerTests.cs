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
        var ex = Assert.Throws<InvalidOperationException>(() => runner.Run(spec, NDRange.Of(1)));
        Assert.Contains("scalar of Int32", ex.Message);
    }
}
