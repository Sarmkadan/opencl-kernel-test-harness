using System.Diagnostics;
using System.Globalization;
using System.Text;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

// Seeded fuzzing of BuildLogParser.Parse. Checks structural invariants only; the exact mapping of
// messages and numbers is covered by BuildLogParserTests. Line and column numbers stay at or below
// nine digits because int overflow for longer numbers is handled by a separate change.
public class BuildLogParserFuzzTests
{
    private const int Seed = 12345;
    private const int Iterations = 2000;
    private const int MaxSourceLines = 40;
    private const int MaxFragments = 30;
    private const int MaxDefines = 5;
    private const int MaxDigits = 9;
    private const int LongLineLength = 50_000;
    private const int TimeBudgetMs = 2000;

    private static readonly string[] Severities = ["error", "warning", "note", "fatal error", "Error", "WARNING"];

    private static readonly string[] Messages =
    [
        "use of undeclared identifier 'undefined_thing'",
        "",
        "💥 emoji message 😀",
        "\u202Eשלום עולם\u202C",
        "tab\tinside message",
        "nul\0in message",
        "colons: a:b:c:1:2: nested",
        "   padded message   ",
    ];

    private static readonly string[] SourceTexts =
    [
        "",
        "    ",
        "\tfloat y = 0.0f;",
        "    a[0] = undefined_thing;",
        "// emoji 😀 and RTL \u202Eשלום",
        "a[get_global_id(0)] += 1; /* 中文 */",
        "}",
    ];

    private static readonly string[] Separators = ["\n", "\r\n", "\r", "\n", ""];

    [Fact]
    public void Parse_HoldsStructuralInvariants_ForRandomLogs()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var sourceLines = RandomSourceLines(rng);
            var spec = new KernelSpec(string.Join('\n', sourceLines), "k", [])
            {
                Defines = RandomDefines(rng),
            };
            var log = RandomLog(rng);

            CheckInvariants(i, log, spec, sourceLines);
        }
    }

    [Theory]
    [InlineData(0)] // empty string
    [InlineData(1)] // only line breaks
    [InlineData(2)] // only whitespace
    [InlineData(3)] // single line of 1 MB
    [InlineData(4)] // binary noise
    [InlineData(5)] // 10,000 diagnostics
    public void Parse_CompletesWithinBudget_ForDegenerateLogs(int caseIndex)
    {
        var spec = new KernelSpec("kernel void k(global float* a)\n{\n    a[0] = undefined_thing;\n}\n", "k", []);
        var log = DegenerateLog(caseIndex);

        var stopwatch = Stopwatch.StartNew();
        var result = BuildLogParser.Parse(log, spec);
        stopwatch.Stop();

        Assert.NotNull(result);
        Assert.True(
            stopwatch.ElapsedMilliseconds < TimeBudgetMs,
            $"case {caseIndex}: Parse took {stopwatch.ElapsedMilliseconds} ms, budget {TimeBudgetMs} ms");
    }

    private static void CheckInvariants(int iteration, string log, KernelSpec spec, string[] sourceLines)
    {
        var first = ParseOrFail(iteration, log, spec);
        var second = ParseOrFail(iteration, log, spec);
        Assert.True(first.SequenceEqual(second), $"iteration {iteration}: second parse of the same log differs");

        foreach (var d in first)
        {
            var where = $"iteration {iteration}: Line={d.Line} Column={d.Column}";
            Assert.True(
                d.Line == 0 || (d.Line >= 1 && d.Line <= sourceLines.Length),
                where + $" is outside 0..{sourceLines.Length}");

            if (d.Line == 0)
            {
                Assert.Null(d.SourceLine);
                Assert.Equal(0, d.Column);
            }
            else
            {
                Assert.Equal(sourceLines[d.Line - 1], d.SourceLine);
            }

            var formatted = d.Format("x.cl");
            Assert.False(formatted.Contains('\r'), where + " Format output contains CR");
        }
    }

    private static IReadOnlyList<CompileDiagnostic> ParseOrFail(int iteration, string log, KernelSpec spec)
    {
        IReadOnlyList<CompileDiagnostic>? result = null;
        var ex = Record.Exception(() => result = BuildLogParser.Parse(log, spec));
        Assert.True(ex is null, $"iteration {iteration}: Parse threw {ex?.GetType().Name}");
        return result!;
    }

    private static string[] RandomSourceLines(Random rng)
    {
        var lines = new string[rng.Next(1, MaxSourceLines + 1)];
        lines[0] = "kernel void k(global float* a)";
        for (var i = 1; i < lines.Length; i++)
        {
            lines[i] = rng.Next(40) == 0
                ? new string('s', LongLineLength)
                : Pick(rng, SourceTexts);
        }

        return lines;
    }

    private static Dictionary<string, string> RandomDefines(Random rng)
    {
        var defines = new Dictionary<string, string>();
        var count = rng.Next(0, MaxDefines + 1);
        for (var i = 0; i < count; i++)
        {
            defines["D" + i.ToString(CultureInfo.InvariantCulture)] = "1";
        }

        return defines;
    }

    private static string RandomLog(Random rng)
    {
        if (rng.Next(50) == 0)
        {
            return RandomNoise(rng, rng.Next(0, 2000));
        }

        var sb = new StringBuilder();
        var fragments = rng.Next(0, MaxFragments + 1);
        for (var i = 0; i < fragments; i++)
        {
            sb.Append(RandomFragment(rng));
            sb.Append(Pick(rng, Separators));
        }

        return sb.ToString();
    }

    private static string RandomFragment(Random rng)
    {
        var sev = Pick(rng, Severities);
        var msg = Pick(rng, Messages);
        switch (rng.Next(16))
        {
            case 0:
                return $"<source>:{Number(rng)}:{Number(rng)}: {sev}: {msg}";
            case 1:
                return $"{Pick(rng, Severities)}: /tmp/kcache/tempfile_{Number(rng)}.cl:{Number(rng)}:{Number(rng)}: {msg}";
            case 2:
                return $@"C:\Users\me\k{Number(rng)}.cl:{Number(rng)}:{Number(rng)}: {sev}: {msg}";
            case 3:
                return $@"error: C:\tmp\tempfile.cl:{Number(rng)}:{Number(rng)}: {msg}";
            case 4:
                return $"k.cl:{Number(rng)}: {sev}: {msg}";
            case 5:
                return $"{sev}: {msg}";
            case 6:
                return Pick(rng, ["error:", "warning:", "fatal error:", "error: ", "note:", "error", ":"]);
            case 7:
                return string.Empty;
            case 8:
                return Pick(rng, [" ", "\t", "   \t  ", "\u00A0", "\u3000"]);
            case 9:
                return $"😀 {sev}: 🔥 {msg} 😀";
            case 10:
                return $"\u202E{sev}: \u202Eשלום {msg}";
            case 11:
                return $"<source>:{Number(rng)}:1: error: " + new string(Pick(rng, ['x', 'a', ':', ' ']), LongLineLength);
            case 12:
                return $"\t<source>:{Number(rng)}:{Number(rng)}:\t{sev}:\t{msg}";
            case 13:
                return $"\0{sev}:\0 {msg}\0";
            case 14:
                return $"{sev}:\r{msg}";
            default:
                return rng.Next(2) == 0 ? "    a[0] = undefined_thing;" : "    ^";
        }
    }

    private static string RandomNoise(Random rng, int length)
    {
        var chars = new char[length];
        for (var i = 0; i < chars.Length; i++)
        {
            chars[i] = (char)rng.Next(0, char.MaxValue + 1);
        }

        return new string(chars);
    }

    private static string DegenerateLog(int caseIndex)
    {
        switch (caseIndex)
        {
            case 0:
                return string.Empty;
            case 1:
                return "\n\n\r\n\r\r\n";
            case 2:
                return " \t \t\t \u00A0\u3000 \r\n\t ";
            case 3:
                return "<source>:3:1: error: " + new string('a', 1_000_000);
            case 4:
                return RandomNoise(new Random(Seed), 200_000);
            default:
                return string.Join('\n', Enumerable.Range(1, 10_000)
                    .Select(i => $"<source>:{i % 3 + 1}:1: error: boom {i}"));
        }
    }

    private static string Number(Random rng)
    {
        var digits = rng.Next(1, MaxDigits + 1);
        long upper = 1;
        for (var i = 0; i < digits; i++)
        {
            upper *= 10;
        }

        return rng.NextInt64(upper).ToString(CultureInfo.InvariantCulture);
    }

    private static T Pick<T>(Random rng, T[] items) => items[rng.Next(items.Length)];
}
