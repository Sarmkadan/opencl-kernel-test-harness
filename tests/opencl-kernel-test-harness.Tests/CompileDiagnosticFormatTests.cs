using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class CompileDiagnosticFormatTests
{
    [Fact]
    public void Caret_PreservesTabs()
    {
        var d = new CompileDiagnostic(DiagnosticSeverity.Error, 3, 4, "boom", "\t\tx = y;");

        Assert.EndsWith("\n    \t\t ^", d.Format("k.cl"));
    }

    [Fact]
    public void Caret_UsesSpacesForNonTabs()
    {
        var d = new CompileDiagnostic(DiagnosticSeverity.Error, 3, 12, "boom", "    a[0] = undefined_thing;");

        Assert.EndsWith(new string(' ', 4 + 11) + "^", d.Format("k.cl"));
    }

    [Fact]
    public void ColumnBeyondLine_IsClamped()
    {
        var d = new CompileDiagnostic(DiagnosticSeverity.Error, 3, 50, "boom", "ab");

        Assert.EndsWith("\n" + new string(' ', 4 + 2) + "^", d.Format("k.cl"));
    }

    [Fact]
    public void NoLocation_OmitsLineAndCaret()
    {
        var d = new CompileDiagnostic(DiagnosticSeverity.Error, 0, 0, "boom", null);

        Assert.Equal("k.cl: error: boom", d.Format("k.cl"));
    }

    [Fact]
    public void ColumnZero_PrintsSourceWithoutCaret()
    {
        var d = new CompileDiagnostic(DiagnosticSeverity.Warning, 3, 0, "boom", "int a;");

        var formatted = d.Format("k.cl");

        Assert.Equal("k.cl(3,0): warning: boom\n    int a;", formatted);
        Assert.DoesNotContain('^', formatted);
    }

    [Fact]
    public void LongLine_IsWindowedAroundColumn()
    {
        var line = new string('a', 5000).Insert(3000, "X");
        var d = new CompileDiagnostic(DiagnosticSeverity.Error, 3, 3001, "boom", line);

        var formatted = d.Format("k.cl");
        var lines = formatted.Split('\n');

        Assert.True(formatted.Length < 400);
        Assert.Contains("...", formatted);
        Assert.Equal('X', lines[1][lines[2].IndexOf('^')]);
    }
}
