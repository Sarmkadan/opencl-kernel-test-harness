using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelBuildExceptionTests
{
    private static readonly KernelSpec Spec = new KernelSpec("kernel void k(global float* a)\n{\n    a[0] = undefined_thing;\n}\n", "k", []) { SourceName = "k.cl" };

    [Fact]
    public void ManyErrors_AreCappedInMessage()
    {
        var log = string.Join("\n", Enumerable.Range(0, 500).Select(i => $"<source>:3:12: error: e{i}"));

        var ex = new KernelBuildException(Spec, log, -11);

        Assert.Contains("e0", ex.Message);
        Assert.Contains("e19", ex.Message);
        Assert.DoesNotContain("e20", ex.Message);
        Assert.Contains("and 480 more errors", ex.Message);
        Assert.Equal(500, ex.Diagnostics.Count);
    }

    [Fact]
    public void ExactlyTwentyErrors_HaveNoSuffix()
    {
        var log = string.Join("\n", Enumerable.Range(0, KernelBuildException.MaxErrorsInMessage).Select(i => $"<source>:3:12: error: e{i}"));

        var ex = new KernelBuildException(Spec, log, -11);

        Assert.Contains("e19", ex.Message);
        Assert.DoesNotContain("more errors", ex.Message);
    }

    [Fact]
    public void HugeUnparsableLog_IsTruncated()
    {
        var log = new string('x', 1_000_000);

        var ex = new KernelBuildException(Spec, log, -11);

        Assert.True(ex.Message.Length < 4400, $"Message length was {ex.Message.Length}.");
        Assert.Contains("more characters", ex.Message);
        Assert.Equal(1_000_000, ex.BuildLog.Length);
    }

    [Fact]
    public void ShortUnparsableLog_IsKeptWhole()
    {
        var ex = new KernelBuildException(Spec, "internal compiler failure", -11);

        Assert.EndsWith("internal compiler failure", ex.Message);
    }

    [Fact]
    public void NullLog_DoesNotThrow()
    {
        KernelBuildException? build = null;
        var ex = Record.Exception(() => build = new KernelBuildException(Spec, null!, -11));

        Assert.Null(ex);
        Assert.NotNull(build);
        Assert.Equal(string.Empty, build.BuildLog);
        Assert.Empty(build.Diagnostics);
    }

    [Fact]
    public void WarningsOnly_FallBackToRawLog()
    {
        var ex = new KernelBuildException(Spec, "<source>:1:1: warning: unused", -11);

        Assert.Contains("warning: unused", ex.Message);
    }
}
