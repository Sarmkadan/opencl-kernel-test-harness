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
    public void Define_RejectsNameWithNewline()
    {
        Assert.Throws<ArgumentException>(() => KernelTest.For("kernel void k() {}").Define("A 1\n#pragma foo", "x"));
    }

    [Fact]
    public void Define_RejectsNullValue()
    {
        Assert.Throws<ArgumentNullException>(() => KernelTest.For("kernel void k() {}").Define("N", null!));
    }

    [Theory]
    [InlineData("a\\")]
    [InlineData("a\\  ")]
    public void Define_RejectsTrailingBackslashValue(string value)
    {
        Assert.Throws<ArgumentException>(() => KernelTest.For("kernel void k() {}").Define("PATH", value));
    }

    [Fact]
    public void Define_AcceptsFunctionLikeMacro()
    {
        var spec = KernelTest.For("kernel void k() {}").Entry("k").Define("SQR(x)", "((x)*(x))").BuildSpec();
        Assert.StartsWith("#define SQR(x) ((x)*(x))\n", spec.BuildProgramText());
    }

    [Fact]
    public void BuildProgramText_RejectsInvalidDefineFromInitProperty()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [])
        {
            Defines = new Dictionary<string, string> { ["A\nB"] = "1" },
        };
        Assert.Throws<InvalidOperationException>(() => spec.BuildProgramText());
    }

    [Fact]
    public void BuildProgramText_MultilineValue_StaysOnOneLine()
    {
        var spec = new KernelSpec("kernel void k() {}", "k", [])
        {
            Defines = new Dictionary<string, string> { ["EXPR"] = "1 +\r\n2" },
        };
        var text = spec.BuildProgramText();
        Assert.Equal("#define EXPR 1 + 2\nkernel void k() {}", text);
        Assert.Equal(1, text.Count(c => c == '\n'));
        Assert.Equal(1, spec.PreludeLineCount);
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
