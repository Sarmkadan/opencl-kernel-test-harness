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

    [Fact]
    public void ThreeDimensionalUnevenRange_VisitsEveryPointExactlyOnce()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(1)]);
        var visited = new List<(long X, long Y, long Z)>();
        using var runner = new ReferenceRunner((item, _) =>
            visited.Add((item.GlobalId(0), item.GlobalId(1), item.GlobalId(2))));

        runner.Run(spec, NDRange.Of(3, 5, 7));

        Assert.Equal(105, visited.Count);
        Assert.Equal(105, visited.Distinct().Count());
        Assert.All(visited, p => Assert.True(p.X is >= 0 and < 3 && p.Y is >= 0 and < 5 && p.Z is >= 0 and < 7));
    }

    [Fact]
    public void ThreeDimensionalRange_LinearIdIsRowMajor()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(1)]);
        var visits = new List<(long LinearId, long Expected)>();
        using var runner = new ReferenceRunner((item, _) =>
            visits.Add((item.LinearId, item.GlobalId(0) + (3 * item.GlobalId(1)) + (15 * item.GlobalId(2)))));

        runner.Run(spec, NDRange.Of(3, 5, 7));

        Assert.Equal(Enumerable.Range(0, 105).Select(i => (long)i), visits.Select(v => v.LinearId));
        Assert.All(visits, v => Assert.Equal(v.Expected, v.LinearId));
    }

    [Fact]
    public void OneDimensionalRange_ReportsDefaultsForMissingDimensions()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(1)]);
        var last = default(WorkItem);
        using var runner = new ReferenceRunner((item, _) => last = item);

        runner.Run(spec, NDRange.Of(4).WithLocal(2));

        Assert.Equal(1, last.WorkDim);
        Assert.Equal(3, last.GlobalId(0));
        Assert.Equal(1, last.LocalId(0));
        Assert.Equal(1, last.GroupId(0));
        foreach (var dim in new[] { 1, 2, 3 })
        {
            Assert.Equal(0, last.GlobalId(dim));
            Assert.Equal(0, last.LocalId(dim));
            Assert.Equal(0, last.GroupId(dim));
            Assert.Equal(1, last.GlobalSize(dim));
            Assert.Equal(1, last.LocalSize(dim));
            Assert.Equal(1, last.NumGroups(dim));
        }
    }

    [Fact]
    public void TwoDimensionalRange_ReportsDefaultsForThirdDimension()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(1)]);
        var last = default(WorkItem);
        using var runner = new ReferenceRunner((item, _) => last = item);

        runner.Run(spec, NDRange.Of(4, 3).WithLocal(2, 3));

        Assert.Equal(2, last.WorkDim);
        Assert.Equal(3, last.GlobalId(0));
        Assert.Equal(2, last.GlobalId(1));
        Assert.Equal(0, last.GlobalId(2));
        Assert.Equal(0, last.LocalId(2));
        Assert.Equal(0, last.GroupId(2));
        Assert.Equal(1, last.GlobalSize(2));
        Assert.Equal(1, last.LocalSize(2));
        Assert.Equal(1, last.NumGroups(2));
    }

    [Fact]
    public void GlobalIdAboveInt32Max_MakesXOverflow_AndRunStopsAtThatItem()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [BufferArg.Out<int>(1)]);
        long calls = 0;
        using var runner = new ReferenceRunner((item, args) =>
        {
            calls++;
            args.Buffer<int>(0)[0] = item.X;
        });

        var ex = Assert.Throws<ReferenceKernelException>(() => runner.Run(spec, NDRange.Of(int.MaxValue + 2L)));

        Assert.Equal(int.MaxValue + 1L, ex.LinearId);
        Assert.Equal(int.MaxValue + 1L, ex.X);
        Assert.IsType<OverflowException>(ex.InnerException);
        Assert.Equal(int.MaxValue + 2L, calls);
    }

    [SkippableFact]
    public void ThreeDimensionalIds_MatchReference_OnDevice()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var device = OpenClRunner.Create();
        const string src = """
            __kernel void ids(__global int* o)
            {
                size_t i = get_global_id(0) + get_global_size(0) * (get_global_id(1) + get_global_size(1) * get_global_id(2));
                __global int* p = o + i * 9;
                p[0] = get_global_id(0);
                p[1] = get_global_id(1);
                p[2] = get_global_id(2);
                p[3] = get_local_id(0);
                p[4] = get_local_id(1);
                p[5] = get_local_id(2);
                p[6] = get_group_id(0);
                p[7] = get_group_id(1);
                p[8] = get_group_id(2);
            }
            """;
        var range = NDRange.Of(6, 4, 5).WithLocal(3, 2, 5);

        var reports = KernelTest.For(src)
            .WithArgs(BufferArg.Out<int>((int)range.TotalWorkItems * 9))
            .Range(range)
            .On(device)
            .ShouldMatch((item, args) =>
            {
                var o = args.Buffer<int>(0);
                var p = (int)item.LinearId * 9;
                o[p] = (int)item.GlobalId(0);
                o[p + 1] = (int)item.GlobalId(1);
                o[p + 2] = (int)item.GlobalId(2);
                o[p + 3] = (int)item.LocalId(0);
                o[p + 4] = (int)item.LocalId(1);
                o[p + 5] = (int)item.LocalId(2);
                o[p + 6] = (int)item.GroupId(0);
                o[p + 7] = (int)item.GroupId(1);
                o[p + 8] = (int)item.GroupId(2);
            });

        Assert.True(reports[0].IsMatch);
    }
}
