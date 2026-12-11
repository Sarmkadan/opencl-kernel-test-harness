using System.Diagnostics;
using System.Text;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

// Seeded checks of KernelSpec entry-point detection on generated sources. The generator records the kernel names it
// emits, in order; expectations come from that record, never from the detector under test.
public class EntryPointDetectionPropertyTests
{
    private const int Seed = 7;
    private const int Iterations = 1000;

    private const string NameHeadChars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    private const string NameTailChars = NameHeadChars + "0123456789";

    private static readonly string[] Whitespace = [" ", "  ", "\t", "\n", "\r\n", " \t\n\t"];
    private static readonly string[] KernelKeywords = ["kernel", "__kernel"];
    private static readonly string[] NonKernelNames = ["kernelHelper", "my_kernel"];
    private static readonly string[] ReservedNames = ["kernel", "__kernel", "void", "float", "return", "global", "helper"];

    private sealed record GeneratedSource(string Source, IReadOnlyList<string> Kernels);

    [Fact]
    public void DetectEntryPoints_MatchesRecordedKernelsInOrder()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var generated = Generate(rng);
            var actual = KernelSpec.DetectEntryPoints(generated.Source);
            Assert.True(
                generated.Kernels.SequenceEqual(actual),
                Describe(i, generated, $"DetectEntryPoints returned [{string.Join(", ", actual)}]"));
        }
    }

    [Fact]
    public void DetectEntryPoint_IsFirstRecordedKernelOrNull()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var generated = Generate(rng);
            string? expected = generated.Kernels.Count == 0 ? null : generated.Kernels[0];
            var actual = KernelSpec.DetectEntryPoint(generated.Source);
            Assert.True(
                string.Equals(expected, actual, StringComparison.Ordinal),
                Describe(i, generated, $"DetectEntryPoint returned '{actual ?? "<null>"}'"));
        }
    }

    [Fact]
    public void DefinePreludeLine_DoesNotChangeDetection()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var generated = Generate(rng);
            var withPrelude = "#define N 1\n" + generated.Source;
            Assert.True(
                generated.Kernels.SequenceEqual(KernelSpec.DetectEntryPoints(withPrelude)),
                Describe(i, generated, "result changed after '#define N 1' prelude"));
            Assert.Equal(KernelSpec.DetectEntryPoint(generated.Source), KernelSpec.DetectEntryPoint(withPrelude));
        }
    }

    [Fact]
    public void Detection_IsDeterministic_AcrossRepeatedCalls()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var generated = Generate(rng);
            var firstAll = KernelSpec.DetectEntryPoints(generated.Source);
            var secondAll = KernelSpec.DetectEntryPoints(generated.Source);
            Assert.True(firstAll.SequenceEqual(secondAll), Describe(i, generated, "DetectEntryPoints differed between calls"));
            Assert.Equal(KernelSpec.DetectEntryPoint(generated.Source), KernelSpec.DetectEntryPoint(generated.Source));
        }
    }

    // Documents a known limitation: the detector masks string literals, so a kernel-looking phrase inside a string is
    // not reported. The test pins that current behaviour; it is not an endorsement of it.
    [Fact]
    public void KernelKeywordInsideStringLiteral_IsNotDetected()
    {
        const string src = "const char* s = \"kernel void x(\";\n";
        Assert.Empty(KernelSpec.DetectEntryPoints(src));
        Assert.Null(KernelSpec.DetectEntryPoint(src));
    }

    [Fact]
    public void UnterminatedBlockComment_DoesNotThrow_AndKeepsPrecedingKernels()
    {
        const string src = "kernel void a(global int* p) {}\n/* kernel void b(global int* p) {}";
        Assert.Equal(["a"], KernelSpec.DetectEntryPoints(src));
        Assert.Equal("a", KernelSpec.DetectEntryPoint(src));
    }

    [Fact]
    public void HundredThousandCharacterSingleLine_CompletesUnderOneSecond()
    {
        var name = new string('a', 99_970);
        var src = $"kernel void {name}(global int* p) {{}}";
        Assert.True(src.Length >= 100_000);

        var sw = Stopwatch.StartNew();
        var names = KernelSpec.DetectEntryPoints(src);
        var first = KernelSpec.DetectEntryPoint(src);
        sw.Stop();

        Assert.Equal([name], names);
        Assert.Equal(name, first);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(1), $"Detection took {sw.Elapsed.TotalMilliseconds:F0} ms");
    }

    [Fact]
    public void KernelHeaderSplitAcrossLines_IsDetected()
    {
        const string src = "kernel void\nname\n(global int* p) {}";
        Assert.Equal(["name"], KernelSpec.DetectEntryPoints(src));
        Assert.Equal("name", KernelSpec.DetectEntryPoint(src));
    }

    private static GeneratedSource Generate(Random rng)
    {
        var eol = rng.Next(2) == 0 ? "\n" : "\r\n";
        var functionCount = rng.Next(1, 7);
        var sb = new StringBuilder();
        var kernels = new List<string>();

        for (var f = 0; f < functionCount; f++)
        {
            if (rng.Next(4) == 0)
            {
                sb.Append("// kernel void fake(").Append(eol);
            }

            if (rng.Next(4) == 0)
            {
                sb.Append("/* kernel void fake( */").Append(Pick(rng, Whitespace)).Append(eol);
            }

            switch (rng.Next(4))
            {
                case 0:
                    sb.Append("float").Append(Pick(rng, Whitespace)).Append("helper(float x)")
                      .Append(Pick(rng, Whitespace)).Append("{ return x; }");
                    break;
                case 1:
                    sb.Append("float").Append(Pick(rng, Whitespace)).Append(Pick(rng, NonKernelNames))
                      .Append("(float x)").Append(Pick(rng, Whitespace)).Append("{ return x; }");
                    break;
                case 2:
                    sb.Append("void").Append(Pick(rng, Whitespace)).Append(Pick(rng, NonKernelNames))
                      .Append("(global int* a)").Append(Pick(rng, Whitespace)).Append("{ }");
                    break;
                default:
                {
                    var name = RandomName(rng);
                    kernels.Add(name);
                    sb.Append(Pick(rng, KernelKeywords)).Append(Pick(rng, Whitespace))
                      .Append("void").Append(Pick(rng, Whitespace))
                      .Append(name).Append(Pick(rng, Whitespace))
                      .Append("(global float* a, int n)").Append(Pick(rng, Whitespace)).Append("{ }");
                    break;
                }
            }

            if (rng.Next(3) == 0)
            {
                sb.Append("  // kernel void fake(");
            }

            sb.Append(eol);
        }

        return new GeneratedSource(sb.ToString(), kernels);
    }

    private static string RandomName(Random rng)
    {
        while (true)
        {
            var sb = new StringBuilder().Append(NameHeadChars[rng.Next(NameHeadChars.Length)]);
            var tailLength = rng.Next(0, 21);
            for (var k = 0; k < tailLength; k++)
            {
                sb.Append(NameTailChars[rng.Next(NameTailChars.Length)]);
            }

            var name = sb.ToString();
            if (Array.IndexOf(ReservedNames, name) < 0)
            {
                return name;
            }
        }
    }

    private static string Pick(Random rng, string[] options) => options[rng.Next(options.Length)];

    private static string Describe(int iteration, GeneratedSource generated, string problem) =>
        $"Iteration {iteration}: {problem}; recorded kernels [{string.Join(", ", generated.Kernels)}].\n" +
        $"Source:\n{generated.Source.Replace("\r", "\\r")}";
}
