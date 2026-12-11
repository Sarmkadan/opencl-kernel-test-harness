using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

/// <summary>
/// Device tests for <see cref="OpenClRunner"/> and <see cref="OpenClEnvironment"/> behaviour not covered by
/// <see cref="OpenClRunnerTests"/>. They are skipped when no OpenCL device is installed.
/// </summary>
public class OpenClRunnerBehaviourTests
{
    [SkippableFact]
    public void Runner_IsReusableAcrossDifferentSpecs()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        var floats = new float[] { 1.5f, -2f, 4f };
        var floatResult = runner.Run(
            new KernelSpec("kernel void f(global const float* a, global float* o) { size_t i = get_global_id(0); o[i] = a[i] * 2.0f; }", "f",
                [BufferArg.In(floats), BufferArg.Out<float>(3)]),
            NDRange.Of(3));
        var expectedFloats = new float[] { 3f, -4f, 8f };
        Assert.Equal(expectedFloats, floatResult.Buffer<float>(1));

        var ints = new int[] { 10, -20, 30 };
        var intResult = runner.Run(
            new KernelSpec("kernel void g(global const int* a, global int* o) { size_t i = get_global_id(0); o[i] = a[i] - 1; }", "g",
                [BufferArg.In(ints), BufferArg.Out<int>(3)]),
            NDRange.Of(3));
        var expectedInts = new int[] { 9, -21, 29 };
        Assert.Equal(expectedInts, intResult.Buffer<int>(1));

        var uints = new uint[] { 1u, 2u, 3u };
        var uintResult = runner.Run(
            new KernelSpec("kernel void h(global const uint* a, global uint* o) { size_t i = get_global_id(0); o[i] = a[i] << 4; }", "h",
                [BufferArg.In(uints), BufferArg.Out<uint>(3)]),
            NDRange.Of(3));
        var expectedUints = new uint[] { 16u, 32u, 48u };
        Assert.Equal(expectedUints, uintResult.Buffer<uint>(1));
    }

    [SkippableFact]
    public void Run_AfterDispose_ThrowsObjectDisposed()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        var spec = new KernelSpec("kernel void k(global float* o) { o[get_global_id(0)] = 1.0f; }", "k", [BufferArg.Out<float>(1)]);

        runner.Dispose();

        Assert.Throws<ObjectDisposedException>(() => runner.Run(spec, NDRange.Of(1)));
    }

    [SkippableFact]
    public void Dispose_Twice_IsSafe()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        runner.Dispose();
        var second = Record.Exception(() => runner.Dispose());

        Assert.Null(second);
    }

    [SkippableFact]
    public void MissingEntryPoint_IsBuildFailure()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void a(global float* o) { o[get_global_id(0)] = 1.0f; }";

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).Entry("nope").WithArgs(BufferArg.Out<float>(1)).Range(1).On(runner)
                .ShouldMatch((_, args) => args.Buffer<float>(0)[0] = 1f));

        Assert.IsType<KernelBuildException>(ex.InnerException);
        Assert.Contains("nope", ex.Message);
    }

    [SkippableFact]
    public void BuildOptions_DefineIsApplied()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void k(global int* o) { o[get_global_id(0)] = K; }";
        var spec = new KernelSpec(src, "k", [BufferArg.Out<int>(4)]) { BuildOptions = "-DK=3" };

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.All(result.Buffer<int>(0), v => Assert.Equal(3, v));
    }

    [SkippableFact]
    public void ByteElements_RoundTrip()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        AssertIntegerRoundTrip(runner, "uchar", new byte[] { 0, 1, byte.MaxValue - 1 }, v => unchecked((byte)(v + 1)));
    }

    [SkippableFact]
    public void ShortElements_RoundTrip()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        AssertIntegerRoundTrip(runner, "short", new short[] { 0, 1, short.MaxValue - 1 }, v => unchecked((short)(v + 1)));
    }

    [SkippableFact]
    public void UintElements_RoundTrip()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        AssertIntegerRoundTrip(runner, "uint", new uint[] { 0u, 1u, uint.MaxValue - 1 }, v => v + 1u);
    }

    [SkippableFact]
    public void LongElements_RoundTrip()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        AssertIntegerRoundTrip(runner, "long", new long[] { 0L, 1L, long.MaxValue - 1 }, v => v + 1L);
    }

    [SkippableFact]
    public void ScalarIntAndUInt_ArePassedByValue()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void k(global int* o, int s, uint u) { o[get_global_id(0)] = s + (int)u; }";
        var spec = new KernelSpec(src, "k", [BufferArg.Out<int>(4), ScalarArg.Of(-5), ScalarArg.Of(7u)]);

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.All(result.Buffer<int>(0), v => Assert.Equal(2, v));
    }

    [SkippableFact]
    public void ReadOnlyInput_IsNotReturnedAndNotModified()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void k(global const float* a, global float* o) { size_t i = get_global_id(0); o[i] = a[i] * 2.0f; }";
        var input = new float[] { 1f, 2f, 3f, 4f };
        var original = (float[])input.Clone();
        var spec = new KernelSpec(src, "k", [BufferArg.In(input), BufferArg.Out<float>(4)]);

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.False(result.Outputs.ContainsKey(0));
        Assert.True(result.Outputs.ContainsKey(1));
        Assert.Equal(original, input);
    }

    [SkippableFact]
    public void TwoOutputBuffers_AreBothCompared()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void k(global int* o1, global int* o2) { size_t i = get_global_id(0); o1[i] = (int)i; o2[i] = 2 * (int)i; }";

        var ex = Assert.Throws<KernelTestFailedException>(() =>
            KernelTest.For(src).WithArgs(BufferArg.Out<int>(4), BufferArg.Out<int>(4)).Range(4).On(runner)
                .ShouldMatch((item, args) =>
                {
                    args.Buffer<int>(0)[item.X] = (int)item.X;
                    args.Buffer<int>(1)[item.X] = (2 * (int)item.X) + 1; // deliberately wrong for arg1 only
                }));

        Assert.Equal(2, ex.Reports.Count);
        Assert.Equal("arg0", ex.Reports[0].BufferName);
        Assert.True(ex.Reports[0].IsMatch);
        Assert.Equal("arg1", ex.Reports[1].BufferName);
        Assert.False(ex.Reports[1].IsMatch);
    }

    [SkippableFact]
    public void InOutBuffer_StartsFromHostData()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void k(global int* y) { y[get_global_id(0)] += 1; }";
        var y = new int[] { 10, 10, 10, 10 };
        var spec = new KernelSpec(src, "k", [BufferArg.InOut(y)]);

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.All(result.Buffer<int>(0), v => Assert.Equal(11, v));
        Assert.All(y, v => Assert.Equal(10, v));
    }

    [SkippableFact]
    public void PlatformFilter_MatchesCaseInsensitively()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        using var filtered = OpenClRunner.Create(new OpenClDeviceOptions { PlatformNameContains = runner.PlatformName.ToUpperInvariant() });

        Assert.Equal(runner.PlatformName, filtered.PlatformName);
    }

    [SkippableFact]
    public void PreferredKindWithoutFallback_ReportsAvailableDevices()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        var kind = new[] { OpenClDeviceKind.Gpu, OpenClDeviceKind.Cpu, OpenClDeviceKind.Accelerator }.First(k => k != runner.DeviceKind);
        var options = new OpenClDeviceOptions { Preferred = kind, AllowFallback = false };

        if (!OpenClRunner.TryCreate(out var other, out var reason, options))
        {
            Assert.Contains("available:", reason);
            return;
        }

        using (other)
        {
            Assert.Equal(kind, other.DeviceKind);
        }
    }

    [SkippableFact]
    public void DefaultDeviceDescription_IsPopulated()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();

        var description = OpenClEnvironment.DefaultDeviceDescription;

        Assert.StartsWith("OpenCL ", description);
        Assert.Contains(runner.PlatformName, description);
    }

    private static void AssertIntegerRoundTrip<T>(OpenClRunner runner, string clType, T[] input, Func<T, T> expected) where T : unmanaged
    {
        var src = $$"""
            kernel void plus_one(global const {{clType}}* a, global {{clType}}* o)
            {
                size_t i = get_global_id(0);
                o[i] = a[i] + ({{clType}})1;
            }
            """;

        var reports = KernelTest.For(src)
            .WithArgs(BufferArg.In(input), BufferArg.Out<T>(input.Length))
            .Range(input.Length)
            .WithTolerance(Tolerance.Exact)
            .On(runner)
            .ShouldMatch((item, args) => args.Buffer<T>(1)[item.X] = expected(args.Buffer<T>(0)[item.X]));

        Assert.True(reports[0].IsMatch);
    }
}
