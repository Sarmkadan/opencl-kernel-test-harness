using System.Diagnostics;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

/// <summary>
/// Device tests. They run against any OpenCL device (POCL on CI) and are skipped when none is installed.
/// </summary>
public class OpenClRunnerTests
{
    private static OpenClRunner CreateRunnerOrSkip()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        return OpenClRunner.Create();
    }

    [SkippableFact]
    public void Saxpy_MatchesReference_OnDevice()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = """
            __kernel void saxpy(__global const float* x, __global float* y, const float a)
            {
                size_t i = get_global_id(0);
                y[i] = a * x[i] + y[i];
            }
            """;
        var x = Enumerable.Range(0, 1024).Select(i => i * 0.25f).ToArray();
        var y = Enumerable.Range(0, 1024).Select(i => 1f - i).ToArray();

        var reports = KernelTest.For(src)
            .WithArgs(BufferArg.In(x), BufferArg.InOut(y), ScalarArg.Of(3f))
            .Range(1024)
            .WithTolerance(Tolerance.Ulps(1))
            .On(runner)
            .ShouldMatch((item, args) =>
            {
                var yy = args.Buffer<float>(1);
                yy[item.X] = (args.Scalar<float>(2) * args.Buffer<float>(0)[item.X]) + yy[item.X];
            });

        Assert.True(reports[0].IsMatch);
        Assert.Equal(1f - 1023, y[1023]);
    }

    [SkippableFact]
    public void TwoDimensionalIntegerKernel_WithDefinesAndLocalSize()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = """
            kernel void idx(global int* o)
            {
                int x = get_global_id(0), y = get_global_id(1);
                o[y * W + x] = x * FACTOR + y + (int)get_group_id(0);
            }
            """;
        KernelTest.For(src).Define("W", "16").Define("FACTOR", "100")
            .WithArgs(BufferArg.Out<int>(16 * 8))
            .Range(NDRange.Of(16, 8).WithLocal(4, 2))
            .On(runner)
            .ShouldMatch((item, args) =>
                args.Buffer<int>(0)[item.LinearId] = (int)((item.GlobalId(0) * 100) + item.GlobalId(1) + item.GroupId(0)));
    }

    [SkippableFact]
    public void PrecisionLossInKernel_IsDetected()
    {
        using var runner = CreateRunnerOrSkip();
        const string halfFree = "kernel void k(global const float* a, global float* o) { size_t i = get_global_id(0); o[i] = a[i] * 1.0001f; }";
        var a = Enumerable.Range(1, 64).Select(i => i * 1.37f).ToArray();
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(halfFree).WithArgs(BufferArg.In(a), BufferArg.Out<float>(64)).Range(64).WithTolerance(Tolerance.Ulps(4)).On(runner)
                .ShouldMatch((item, args) => args.Buffer<float>(1)[item.X] = args.Buffer<float>(0)[item.X]));
        Assert.NotEmpty(ex.Reports[0].FirstMismatches);
    }

    [SkippableFact]
    public void CompileError_IsReportedWithMappedLine()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void broken(global float* o)\n{\n    o[0] = not_declared;\n}\n";
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).Define("UNUSED", "1").SourceName("broken.cl")
                .WithArgs(BufferArg.Out<float>(1)).Range(1).On(runner)
                .ShouldMatch((_, args) => args.Buffer<float>(0)[0] = 0));

        var build = Assert.IsType<KernelBuildException>(ex.InnerException);
        var error = Assert.Single(build.Diagnostics, d => d.Severity == DiagnosticSeverity.Error);
        Assert.Equal(3, error.Line);
        Assert.Contains("broken.cl(3,", ex.Message);
    }

    [SkippableFact]
    public void ArgumentCountMismatch_FailsClearly()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global float* o, float v) { o[get_global_id(0)] = v; }";
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).WithArgs(BufferArg.Out<float>(4)).Range(4).On(runner)
                .ShouldMatch((item, args) => args.Buffer<float>(0)[item.X] = 0));
        Assert.Contains("declares 2 arguments but 1 were supplied", ex.Message);
    }

    [Fact]
    public void DescribeArgMismatch_Scalar_WithKernelInfo()
    {
        var message = OpenClRunner.DescribeArgMismatch(2, ScalarArg.Of(3.0, "a"), 8, isBuffer: false, "float", "a", -51);
        Assert.Contains("Argument 2 ('a')", message);
        Assert.Contains("Double (8 bytes)", message);
        Assert.Contains("'float a'", message);
        Assert.Contains("-51", message);
    }

    [Fact]
    public void DescribeArgMismatch_Scalar_WithoutKernelInfo()
    {
        var message = OpenClRunner.DescribeArgMismatch(2, ScalarArg.Of(3.0), 8, isBuffer: false, null, null, -51);
        Assert.Contains("the kernel parameter", message);
        Assert.DoesNotContain("'float", message);
    }

    [Fact]
    public void DescribeArgMismatch_Buffer()
    {
        var message = OpenClRunner.DescribeArgMismatch(0, BufferArg.Out<float>(4), 8, isBuffer: true, "float", "v", -51);
        Assert.Contains("Argument 0 ('arg0')", message);
        Assert.Contains("buffer of Single", message);
    }

    [SkippableFact]
    public void DoubleScalarForFloatParameter_FailsClearly()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global float* o, float v) { o[get_global_id(0)] = v; }";
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).WithArgs(BufferArg.Out<float>(4), ScalarArg.Of(2.0)).Range(4).On(runner)
                .ShouldMatch((item, args) => args.Buffer<float>(0)[item.X] = 2f));
        Assert.Contains("Argument 1", ex.Message);
        Assert.Contains("Double", ex.Message);
        Assert.Contains("8 bytes", ex.Message);
    }

    [SkippableFact]
    public void LongScalarForIntParameter_FailsClearly()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global int* o, int v) { o[get_global_id(0)] = v; }";
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).WithArgs(BufferArg.Out<int>(4), ScalarArg.Of(5L)).Range(4).On(runner)
                .ShouldMatch((item, args) => args.Buffer<int>(0)[item.X] = 5));
        Assert.Contains("Argument 1", ex.Message);
        Assert.Contains("Int64", ex.Message);
        Assert.Contains("8 bytes", ex.Message);
    }

    [SkippableFact]
    public void LocalSizeAboveWorkGroupLimit_IsRejectedBeforeEnqueue()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global float* o) { o[get_global_id(0)] = 1.0f; }";
        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).WithArgs(BufferArg.Out<float>(8192)).Range(NDRange.Of(8192).WithLocal(8192)).On(runner)
                .ShouldMatch((item, args) => args.Buffer<float>(0)[item.X] = 1f));
        Assert.Contains("Local work-group size 8192 (local = 8192) exceeds the limit for kernel 'k'", ex.Message);
        Assert.Contains("CL_DEVICE_MAX_WORK_GROUP_SIZE", ex.Message);
        Assert.Contains("CL_KERNEL_WORK_GROUP_SIZE", ex.Message);
    }

    [SkippableFact]
    public void LongKernel_TimesOutAndFaultsRunner()
    {
        using var runner = CreateRunnerOrSkip();
        // A serial dependency chain of about 4 billion iterations: finite, but far longer than the 100 ms deadline.
        const string src = """
            kernel void spin(global uint* o, const uint n)
            {
                uint acc = 0;
                for (uint i = 0; i < n; i++)
                {
                    acc = (acc ^ i) * 2654435761u + (acc >> 7);
                }
                o[get_global_id(0)] = acc;
            }
            """;
        var spec = new KernelSpec(src, "spin", [BufferArg.Out<uint>(1), ScalarArg.Of(4_000_000_000u)]);
        var builder = KernelTest.For(src).WithArgs(BufferArg.Out<uint>(1), ScalarArg.Of(4_000_000_000u)).Range(1)
            .On(runner).Timeout(TimeSpan.FromMilliseconds(100));

        var ex = Assert.Throws<KernelTestFailedException>(() => builder.ShouldMatch((_, args) => args.Buffer<uint>(0)[0] = 0));

        Assert.Contains("did not finish kernel 'spin' before the deadline", ex.Message);
        Assert.Contains("gave up after", ex.Message);
        Assert.True(runner.IsFaulted);
        Assert.Throws<InvalidOperationException>(() => runner.Run(spec, NDRange.Of(1)));
    }

    [Fact]
    public void MissingPlatform_IsReportedWithoutThrowing()
    {
        var ok = OpenClRunner.TryCreate(out _, out var reason, new OpenClDeviceOptions { PlatformNameContains = "no-such-platform-xyz" });
        Assert.False(ok);
        Assert.False(string.IsNullOrEmpty(reason));
    }

    [SkippableFact]
    public void TryCreate_WithMissingPlatform_ReturnsReasonAndNullRunnerSemantics()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        var options = new OpenClDeviceOptions { PlatformNameContains = "no-such-platform-xyz" };

        var first = OpenClRunner.TryCreate(out var runner1, out var reason1, options);
        var second = OpenClRunner.TryCreate(out var runner2, out var reason2, options);

        Assert.False(first);
        Assert.False(second);
        Assert.Null(runner1);
        Assert.Null(runner2);
        Assert.False(string.IsNullOrEmpty(reason1));
        Assert.Equal(reason1, reason2);
    }

    [SkippableFact]
    public void TryCreate_RepeatedFailures_DoNotLeakNativeLibraryHandles()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        var options = new OpenClDeviceOptions { PlatformNameContains = "no-such-platform-xyz" };
        OpenClRunner.TryCreate(out _, out _, options);

        var memoryBefore = StableTotalMemory();
        using var processBefore = Process.GetCurrentProcess();
        var handlesBefore = processBefore.HandleCount;

        for (var i = 0; i < 200; i++)
        {
            Assert.False(OpenClRunner.TryCreate(out _, out _, options));
        }

        var memoryGrowth = StableTotalMemory() - memoryBefore;
        using var processAfter = Process.GetCurrentProcess();
        var handleGrowth = processAfter.HandleCount - handlesBefore;
        Assert.True(memoryGrowth < 5L * 1024 * 1024, $"managed memory grew by {memoryGrowth} bytes");
        Assert.True(handleGrowth < 50, $"process handle count grew by {handleGrowth}");
    }

    private static long StableTotalMemory()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        return GC.GetTotalMemory(true);
    }

    [SkippableFact]
    public void ImplicitLocalSize_IsSharedWithReference()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global int* o){ o[get_global_id(0)] = (int)get_local_size(0) * 1000 + (int)get_group_id(0); }";
        var reports = KernelTest.For(src)
            .WithArgs(BufferArg.Out<int>(256))
            .Range(NDRange.Of(256))
            .On(runner)
            .ShouldMatch((item, args) =>
                args.Buffer<int>(0)[item.X] = ((int)item.LocalSize(0) * 1000) + (int)item.GroupId(0));

        Assert.True(reports[0].IsMatch);
    }

    [SkippableFact]
    public void ExplicitLocalSize_IsUnchanged()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global int* o){ o[get_global_id(0)] = (int)get_local_size(0); }";
        var spec = KernelTest.For(src).WithArgs(BufferArg.Out<int>(64)).BuildSpec();
        var range = NDRange.Of(64).WithLocal(16);

        Assert.Equal(range, runner.ResolveRange(spec, range));
    }

    [SkippableFact]
    public void UnknownEntry_ListsAvailableKernels()
    {
        using var runner = CreateRunnerOrSkip();
        const string src = "kernel void k(global int* o){ o[get_global_id(0)] = 1; }";

        var ex = Assert.Throws<KernelTestFailedException>(() => KernelTest.For(src)
            .Entry("K")
            .WithArgs(BufferArg.Out<int>(4))
            .Range(4)
            .On(runner)
            .ShouldMatch((item, args) => args.Buffer<int>(0)[item.X] = 1));

        Assert.Contains("Did you mean 'k'", ex.Message);
    }

    [Fact]
    public void LargestDivisorAtMost_PicksLargestDivisorWithinLimit()
    {
        Assert.Equal(50, OpenClRunner.LargestDivisorAtMost(100, 64));
        Assert.Equal(1, OpenClRunner.LargestDivisorAtMost(97, 64));
    }

    [Fact]
    public void SelectLocalSize_KeepsProductWithinKernelLimit()
    {
        var local = OpenClRunner.SelectLocalSize([64, 64], [1024, 1024], 256);

        Assert.Equal([64L, 4L], local);
    }
}
