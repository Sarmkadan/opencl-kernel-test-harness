using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class BuildLogParserTests
{
    private const string Source = "kernel void k(global float* a)\n{\n    a[0] = undefined_thing;\n}\n";

    [Fact]
    public void ParsesClangStyleErrors_WithLineAndColumn()
    {
        var spec = new KernelSpec(Source, "k", []);
        const string log = "<source>:3:12: error: use of undeclared identifier 'undefined_thing'\n    a[0] = undefined_thing;\n           ^\n1 error generated.";

        var d = Assert.Single(BuildLogParser.Parse(log, spec));

        Assert.Equal(DiagnosticSeverity.Error, d.Severity);
        Assert.Equal(3, d.Line);
        Assert.Equal(12, d.Column);
        Assert.Equal("    a[0] = undefined_thing;", d.SourceLine);
    }

    [Fact]
    public void SubtractsDefinePrelude_FromLineNumbers()
    {
        var spec = new KernelSpec(Source, "k", [])
        {
            Defines = new Dictionary<string, string> { ["A"] = "1", ["B"] = "2" },
            SourceName = "kernels/k.cl",
        };
        var d = Assert.Single(BuildLogParser.Parse("input.cl:5:12: error: boom", spec));

        Assert.Equal(3, d.Line);
        var formatted = d.Format(spec.SourceName);
        Assert.StartsWith("kernels/k.cl(3,12): error: boom", formatted);
        Assert.EndsWith(new string(' ', 4 + 11) + "^", formatted);
    }

    [Fact]
    public void ParsesPoclSeverityFirstFormat()
    {
        var spec = new KernelSpec(Source, "k", []) { Defines = new Dictionary<string, string> { ["X"] = "1" } };
        var d = Assert.Single(BuildLogParser.Parse("error: /root/.cache/pocl/kcache/tempfile_7T0HvF.cl:4:12: use of undeclared identifier 'undefined_thing'", spec));
        Assert.Equal(DiagnosticSeverity.Error, d.Severity);
        Assert.Equal(3, d.Line);
        Assert.Equal(12, d.Column);
        Assert.Equal("use of undeclared identifier 'undefined_thing'", d.Message);
    }

    [Fact]
    public void DiagnosticsInPrelude_HaveNoUserLine()
    {
        var spec = new KernelSpec(Source, "k", []) { Defines = new Dictionary<string, string> { ["A"] = "(" } };
        var d = Assert.Single(BuildLogParser.Parse("<source>:1:11: error: expected expression", spec));
        Assert.Equal(0, d.Line);
        Assert.Null(d.SourceLine);
    }

    [Fact]
    public void ParsesWarningsNotesAndUnlocatedErrors()
    {
        var spec = new KernelSpec(Source, "k", []);
        const string log = "<source>:1:1: warning: unused\r\n<source>:2:1: note: here\r\nerror: linking failed\r\n";
        var ds = BuildLogParser.Parse(log, spec);
        Assert.Equal([DiagnosticSeverity.Warning, DiagnosticSeverity.Note, DiagnosticSeverity.Error], ds.Select(x => x.Severity));
        Assert.Equal(0, ds[2].Line);
    }

    [Fact]
    public void KernelBuildException_MessageListsMappedErrors()
    {
        var spec = new KernelSpec(Source, "k", []) { SourceName = "k.cl" };
        var ex = new KernelBuildException(spec, "<source>:3:12: error: use of undeclared identifier 'undefined_thing'", -11);
        Assert.Contains("failed to build with CL_BUILD_PROGRAM_FAILURE (-11)", ex.Message);
        Assert.Contains("k.cl(3,12): error: use of undeclared identifier", ex.Message);
        Assert.Single(ex.Diagnostics);
    }

    [Fact]
    public void ParsesWindowsDriveLetterPath()
    {
        var spec = new KernelSpec(Source, "k", []);
        var d = Assert.Single(BuildLogParser.Parse(@"C:\Users\me\k.cl:3:12: error: boom", spec));

        Assert.Equal(DiagnosticSeverity.Error, d.Severity);
        Assert.Equal(3, d.Line);
        Assert.Equal(12, d.Column);
        Assert.Equal("boom", d.Message);
        Assert.Equal("    a[0] = undefined_thing;", d.SourceLine);
    }

    [Fact]
    public void ParsesPoclSeverityFirst_WithDriveLetter()
    {
        var spec = new KernelSpec(Source, "k", []);
        var d = Assert.Single(BuildLogParser.Parse(@"error: C:\tmp\tempfile.cl:3:12: boom", spec));

        Assert.Equal(3, d.Line);
        Assert.Equal(12, d.Column);
        Assert.Equal("boom", d.Message);
    }

    [Fact]
    public void HugeLineNumber_DoesNotThrow()
    {
        var spec = new KernelSpec(Source, "k", []);
        var d = Assert.Single(BuildLogParser.Parse("k.cl:99999999999:1: error: x", spec));

        Assert.Equal(DiagnosticSeverity.Error, d.Severity);
        Assert.Equal(0, d.Line);
        Assert.Contains("x", d.Message);
    }

    [Fact]
    public void HugeColumn_BecomesZero()
    {
        var spec = new KernelSpec(Source, "k", []);
        var d = Assert.Single(BuildLogParser.Parse("k.cl:3:99999999999: error: x", spec));

        Assert.Equal(3, d.Line);
        Assert.Equal(0, d.Column);
    }

    [Fact]
    public void Parse_NeverThrows_OnRandomInput()
    {
        var spec = new KernelSpec(Source, "k", []);
        const string alphabet = "abc:0123456789 \n\r<>/\\.errorwarningnote";
        var rnd = new Random(1234);
        for (var i = 0; i < 2000; i++)
        {
            var chars = new char[rnd.Next(0, 201)];
            for (var j = 0; j < chars.Length; j++)
            {
                chars[j] = alphabet[rnd.Next(alphabet.Length)];
            }

            var ds = BuildLogParser.Parse(new string(chars), spec);
            foreach (var d in ds)
            {
                Assert.True(d.Line >= 0);
                Assert.True(d.Column >= 0);
            }
        }
    }

    [Fact]
    public void KernelBuildException_SurvivesMalformedLog()
    {
        var spec = new KernelSpec(Source, "k", []) { SourceName = "k.cl" };
        var ex = Record.Exception(() => new KernelBuildException(spec, "k.cl:99999999999:1: error: x", -11));
        Assert.Null(ex);
    }
}
