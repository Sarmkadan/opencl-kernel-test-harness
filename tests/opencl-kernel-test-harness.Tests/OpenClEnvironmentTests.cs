using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

/// <summary>Probe wrapping and environment switch, exercised without touching a native OpenCL runtime.</summary>
public class OpenClEnvironmentTests
{
    [Fact]
    public void RunProbe_WrapsBadImageFormat_IntoUnavailable()
    {
        var result = OpenClEnvironment.RunProbe(() => throw new BadImageFormatException("bad arch"));

        Assert.False(result.Available);
        Assert.Contains("BadImageFormatException", result.Reason);
        Assert.Contains("bad arch", result.Reason);
    }

    [Fact]
    public void RunProbe_PassesSuccessThrough()
    {
        var result = OpenClEnvironment.RunProbe(() => (true, string.Empty, "OpenCL CPU 'pocl' on 'Portable'"));

        Assert.True(result.Available);
        Assert.Equal(string.Empty, result.Reason);
        Assert.Equal("OpenCL CPU 'pocl' on 'Portable'", result.Description);
    }

    [Fact]
    public void RunProbe_DoesNotSwallowOutOfMemory()
    {
        // CA2201 forbids creating OutOfMemoryException; the test needs exactly that exception to verify it is not swallowed.
#pragma warning disable CA2201
        Assert.Throws<OutOfMemoryException>(() =>
            OpenClEnvironment.RunProbe(() => throw new OutOfMemoryException()));
#pragma warning restore CA2201
    }

    [Fact]
    public void DisabledByEnvironment_ReasonMentionsVariable()
    {
        var result = OpenClEnvironment.Evaluate(name => name == "OCLTH_DISABLE_OPENCL" ? "1" : null);

        Assert.False(result.Available);
        Assert.Contains("OCLTH_DISABLE_OPENCL", result.Reason);
    }
}
