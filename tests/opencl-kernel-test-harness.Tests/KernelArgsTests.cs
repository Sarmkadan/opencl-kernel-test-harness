using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelArgsTests
{
    private const string Source = "kernel void k() {}";

    public static TheoryData<Action> SignednessMismatches => new()
    {
        () => AssertBufferReinterpretationRejected<short, ushort>(),
        () => AssertBufferReinterpretationRejected<ushort, short>(),
        () => AssertBufferReinterpretationRejected<long, ulong>(),
        () => AssertBufferReinterpretationRejected<ulong, long>(),
        () => AssertBufferReinterpretationRejected<sbyte, byte>(),
        () => AssertBufferReinterpretationRejected<byte, sbyte>(),
    };

    [Fact]
    public void Buffer_RejectsSameSizeIntegerReinterpretation()
    {
        var spec = new KernelSpec(Source, "k", [BufferArg.Out<int>(4)]);
        Exception? caught = null;
        using var runner = new ReferenceRunner((item, args) =>
        {
            try
            {
                _ = args.Buffer<uint>(0);
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        runner.Run(spec, NDRange.Of(1));

        var ex = Assert.IsType<InvalidOperationException>(caught);
        Assert.Contains("buffer of Int32", ex.Message);
        Assert.Contains("UInt32", ex.Message);
    }

    [Theory]
    [MemberData(nameof(SignednessMismatches))]
    public void Buffer_RejectsSignednessMismatch(Action assertRejected) => assertRejected();

    [Fact]
    public void Buffer_ExactType_Works()
    {
        var input = new[] { -1, 2, -3 };
        var spec = new KernelSpec(Source, "k", [BufferArg.In(input), BufferArg.Out<int>(3)]);
        using var runner = new ReferenceRunner((item, args) =>
            args.Buffer<int>(1)[item.X] = args.Buffer<int>(0)[item.X]);

        var result = runner.Run(spec, NDRange.Of(3));

        Assert.Equal(input, result.Buffer<int>(1));
    }

    [Fact]
    public void Scalar_WrongType_Throws()
    {
        var spec = new KernelSpec(Source, "k", [ScalarArg.Of(1f)]);
        Exception? caught = null;
        using var runner = new ReferenceRunner((item, args) =>
        {
            try
            {
                _ = args.Scalar<int>(0);
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        runner.Run(spec, NDRange.Of(1));

        var ex = Assert.IsType<InvalidOperationException>(caught);
        Assert.Contains("scalar of Single", ex.Message);
    }

    [Fact]
    public void Scalar_OnBuffer_Throws()
    {
        var spec = new KernelSpec(Source, "k", [BufferArg.Out<int>(1)]);
        Exception? caught = null;
        using var runner = new ReferenceRunner((item, args) =>
        {
            try
            {
                _ = args.Scalar<int>(0);
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        runner.Run(spec, NDRange.Of(1));

        var ex = Assert.IsType<InvalidOperationException>(caught);
        Assert.Contains("buffer of Int32", ex.Message);
    }

    [Fact]
    public void IndexOutOfRange_Throws()
    {
        var spec = new KernelSpec(Source, "k", [ScalarArg.Of(1), BufferArg.Out<int>(1)]);
        Exception? below = null;
        Exception? above = null;
        using var runner = new ReferenceRunner((item, args) =>
        {
            try
            {
                _ = args.Buffer<int>(-1);
            }
            catch (Exception ex)
            {
                below = ex;
            }

            try
            {
                _ = args.Buffer<int>(args.Count);
            }
            catch (Exception ex)
            {
                above = ex;
            }
        });

        runner.Run(spec, NDRange.Of(1));

        Assert.Contains("Kernel has 2 arguments", Assert.IsType<ArgumentOutOfRangeException>(below).Message);
        Assert.Contains("Kernel has 2 arguments", Assert.IsType<ArgumentOutOfRangeException>(above).Message);
    }

    [Fact]
    public void Count_ReturnsArgumentCount()
    {
        var spec = new KernelSpec(Source, "k", [ScalarArg.Of(1), BufferArg.Out<int>(1), ScalarArg.Of(2f)]);
        var count = -1;
        using var runner = new ReferenceRunner((item, args) => count = args.Count);

        runner.Run(spec, NDRange.Of(1));

        Assert.Equal(3, count);
    }

    [Fact]
    public void RunResult_Buffer_RejectsReinterpretation()
    {
        var spec = new KernelSpec(Source, "k", [BufferArg.Out<int>(4)]);
        using var runner = new ReferenceRunner((item, args) => args.Buffer<int>(0)[item.X] = -1);

        var result = runner.Run(spec, NDRange.Of(4));

        Assert.Throws<InvalidCastException>(() => result.Buffer<uint>(0));
    }

    [Fact]
    public void RunResult_Buffer_NonOutput_ThrowsKeyNotFound()
    {
        var input = new[] { 1, 2 };
        var spec = new KernelSpec(Source, "k", [BufferArg.In(input), BufferArg.Out<int>(2)]);
        using var runner = new ReferenceRunner((_, _) => { });

        var result = runner.Run(spec, NDRange.Of(1));

        Assert.Throws<KeyNotFoundException>(() => result.Buffer<int>(0));
    }

    [Fact]
    public void Buffer_OfWrongElementType_Throws()
    {
        var ex = Assert.IsType<InvalidOperationException>(CaptureAccess(args => _ = args.Buffer<int>(0)));
        Assert.Contains("buffer of Single", ex.Message);
    }

    [Fact]
    public void Buffer_OfScalarArgument_Throws()
    {
        var ex = Assert.IsType<InvalidOperationException>(CaptureAccess(args => _ = args.Buffer<float>(2)));
        Assert.Contains("scalar of Int32", ex.Message);
    }

    [Fact]
    public void Scalar_WithWrongType_Throws()
    {
        // The boxed Int32 is not an Int64, so no implicit widening applies.
        var ex = Assert.IsType<InvalidOperationException>(CaptureAccess(args => _ = args.Scalar<long>(2)));
        Assert.Contains("scalar of Int32", ex.Message);
    }

    [Fact]
    public void RunResult_Buffer_ForInputArgument_ThrowsKeyNotFound()
    {
        var result = RunMixed((item, args) => args.Buffer<int>(1)[item.X] = item.X);

        var ex = Assert.IsType<KeyNotFoundException>(Record.Exception(() => result.Buffer<float>(0)));
        Assert.Contains("not an output buffer", ex.Message);
    }

    [Fact]
    public void RunResult_Buffer_WithWrongType_ThrowsInvalidCast()
    {
        var result = RunMixed((item, args) => args.Buffer<int>(1)[item.X] = item.X);

        var ex = Assert.IsType<InvalidCastException>(Record.Exception(() => result.Buffer<float>(1)));
        Assert.Contains("Int32, not Single", ex.Message);
    }

    [Fact]
    public void RunResult_Outputs_ContainsOnlyComparedBuffers()
    {
        var result = RunMixed((item, args) => args.Buffer<int>(1)[item.X] = item.X);

        Assert.Equal(1, Assert.Single(result.Outputs).Key);
    }

    private static KernelSpec MixedSpec()
        => new(Source, "k", [BufferArg.In(new float[2]), BufferArg.Out<int>(2), ScalarArg.Of(7)]);

    private static KernelRunResult RunMixed(WorkItemKernel kernel)
    {
        using var runner = new ReferenceRunner(kernel);
        return runner.Run(MixedSpec(), NDRange.Of(2));
    }

    private static Exception? CaptureAccess(Action<KernelArgs> access)
    {
        Exception? caught = null;
        using var runner = new ReferenceRunner((_, args) =>
        {
            try
            {
                access(args);
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        runner.Run(MixedSpec(), NDRange.Of(1));
        return caught;
    }

    private static void AssertBufferReinterpretationRejected<TDeclared, TRequested>()
        where TDeclared : unmanaged
        where TRequested : unmanaged
    {
        var spec = new KernelSpec(Source, "k", [BufferArg.Out<TDeclared>(4)]);
        Exception? caught = null;
        using var runner = new ReferenceRunner((item, args) =>
        {
            try
            {
                _ = args.Buffer<TRequested>(0);
            }
            catch (Exception ex)
            {
                caught = ex;
            }
        });

        runner.Run(spec, NDRange.Of(1));

        var ex = Assert.IsType<InvalidOperationException>(caught);
        Assert.Contains($"buffer of {typeof(TDeclared).Name}", ex.Message);
        Assert.Contains(typeof(TRequested).Name, ex.Message);
    }
}
