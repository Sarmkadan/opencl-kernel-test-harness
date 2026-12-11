using System.Text;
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
    public void DetectEntryPoints_HandlesMultipleAttributes()
    {
        const string src = """
            __kernel __attribute__((vec_type_hint(float4))) __attribute__((reqd_work_group_size(8,8,1))) void blur(global float* a) {}
            """;
        Assert.Equal(["blur"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoints_AttributeAfterReturnType()
    {
        const string src = "__kernel void __attribute__((reqd_work_group_size(4,1,1))) k2(global int* a) {}";
        Assert.Equal(["k2"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoints_SkipsIfZeroBlocks()
    {
        const string src = """
            #if 0
            kernel void draft(global int* a) {}
            #else
            kernel void real(global int* a) {}
            #endif
            kernel void other(global int* b) {}
            """;
        Assert.Equal(["real", "other"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoints_NestedIfInsideIfZero()
    {
        const string src = """
            #if 0
            #ifdef X
            #endif
            kernel void draft(global int* a) {}
            #endif
            kernel void real(global int* b) {}
            """;
        Assert.Equal(["real"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoints_IgnoresCommentMarkersInStrings()
    {
        const string src = """
            #include "a//b.cl"
            kernel void k(global int* a) {}
            """;
        Assert.Equal(["k"], KernelSpec.DetectEntryPoints(src));
    }

    [Fact]
    public void DetectEntryPoints_RandomisedRoundTrip()
    {
        var rng = new Random(42);
        string[] whitespace = [" ", "  ", "\t", "\n", "\r\n", " \n  "];
        string Ws() => whitespace[rng.Next(whitespace.Length)];
        string Attr() => $"__attribute__(({(rng.Next(2) == 0 ? "reqd_work_group_size" : "vec_type_hint")}({rng.Next(1, 9)},{rng.Next(1, 9)},1)))";

        for (var iteration = 0; iteration < 300; iteration++)
        {
            var names = new List<string>();
            var count = rng.Next(1, 6);
            while (names.Count < count)
            {
                var name = "k" + new string(Enumerable.Range(0, rng.Next(3, 9)).Select(_ => (char)('a' + rng.Next(26))).ToArray());
                if (!names.Contains(name))
                {
                    names.Add(name);
                }
            }

            var sb = new StringBuilder();
            foreach (var name in names)
            {
                if (rng.Next(3) == 0)
                {
                    sb.Append(rng.Next(2) == 0 ? "// kernel void decoy(" : "/* kernel void decoy( */").Append('\n');
                }

                var attrs = Enumerable.Range(0, rng.Next(3)).Select(_ => Attr()).ToList();
                var keyword = rng.Next(2) == 0 ? "kernel" : "__kernel";
                sb.Append(keyword).Append(Ws());
                // Attributes may sit before 'void' or between 'void' and the name (no attributes -> plain declaration).
                var splitAt = attrs.Count == 0 ? 0 : rng.Next(attrs.Count + 1);
                foreach (var attr in attrs.Take(splitAt))
                {
                    sb.Append(attr).Append(Ws());
                }

                sb.Append("void").Append(Ws());
                foreach (var attr in attrs.Skip(splitAt))
                {
                    sb.Append(attr).Append(Ws());
                }

                sb.Append(name).Append(Ws()).Append("(global int* a)").Append(Ws()).Append("{}").Append('\n');
            }

            Assert.Equal(names.ToList(), KernelSpec.DetectEntryPoints(sb.ToString()));
        }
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
