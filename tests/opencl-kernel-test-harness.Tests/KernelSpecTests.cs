using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelSpecTests
{
    [Fact]
    public void DetectEntryPoint_FindsFirstKernel_IgnoringComments()
    {
        const string src = """
            // __kernel void commented(int x) {}
            /* kernel void alsoCommented() */
            float helper(float x) { return x; }
            __kernel __attribute__((reqd_work_group_size(64,1,1))) void scale(global float* a) {}
            kernel void second(global int* b) {}
            """;
        Assert.Equal("scale", KernelSpec.DetectEntryPoint(src));
        Assert.Equal(["scale", "second"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoint_ReturnsNullWithoutKernels()
    {
        Assert.Null(KernelSpec.DetectEntryPoint("float f(float x) { return x; }"));
    }

    [Fact]
    public void BuildProgramText_PrependsDefinesAsPrelude()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [])
        {
            Defines = new Dictionary<string, string> { ["N"] = "16", ["SCALE"] = "2.0f" },
        };
        Assert.Equal("#define N 16\n#define SCALE 2.0f\nkernel void k() {}", spec.BuildProgramText());
        Assert.Equal(2, spec.PreludeLineCount);
    }

    [Fact]
    public void BufferArg_RejectsEmptyData_AndNeverAliasesInput()
    {
        Assert.Throws<ArgumentException>(() => BufferArg.In(Array.Empty<float>()));
        var data = new[] { 1f };
        var copy = (float[])BufferArg.InOut(data).CreateWorkingValue();
        copy[0] = 5;
        Assert.Equal(1f, data[0]);
    }
}
