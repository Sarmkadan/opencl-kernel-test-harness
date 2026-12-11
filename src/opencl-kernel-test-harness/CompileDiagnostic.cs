using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace OpenClKernelTestHarness;

/// <summary>
/// Severity of a compiler diagnostic.
/// </summary>
public enum DiagnosticSeverity
{
    /// <summary>Informational note.</summary>
    Note,

    /// <summary>Warning.</summary>
    Warning,

    /// <summary>Error.</summary>
    Error,
}

/// <summary>
/// A compiler diagnostic mapped back to the user's source (define prelude removed).
/// </summary>
/// <param name="Severity">Severity.</param>
/// <param name="Line">1-based line in <see cref="KernelSpec.Source"/>, or 0 if the diagnostic points into the prelude or has no location.</param>
/// <param name="Column">1-based column, or 0 when unknown.</param>
/// <param name="Message">Compiler message.</param>
/// <param name="SourceLine">The text of the referenced source line, when available.</param>
public sealed record CompileDiagnostic(DiagnosticSeverity Severity, int Line, int Column, string Message, string? SourceLine)
{
    private const int MaxEchoedWidth = 160;
    private const int EchoContextBefore = 80;

    /// <summary>Formats the diagnostic MSBuild-style with a caret under the column.</summary>
    public string Format(string sourceName)
    {
        var inv = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        var sev = Severity.ToString().ToLowerInvariant();
        sb.Append(Line > 0 ? string.Create(inv, $"{sourceName}({Line},{Column}): {sev}: {Message}") : $"{sourceName}: {sev}: {Message}");
        if (SourceLine is not null)
        {
            var (shown, caretAt) = WindowSourceLine(SourceLine);
            sb.Append('\n').Append("    ").Append(shown);
            if (caretAt >= 0)
            {
                sb.Append('\n').Append("    ").Append(CaretPadding(shown, caretAt)).Append('^');
            }
        }

        return sb.ToString();
    }

    // Returns the text to echo and the index in it under which the caret goes (-1 for no caret).
    // Long lines are cut to a window around the column, with "..." marking each cut end.
    private (string Text, int CaretIndex) WindowSourceLine(string line)
    {
        if (line.Length <= MaxEchoedWidth)
        {
            return (line, Column > 0 ? Math.Min(Column - 1, line.Length) : -1);
        }

        if (Column <= 0)
        {
            return (line[..MaxEchoedWidth] + "...", -1);
        }

        var column = Math.Min(Column - 1, line.Length);
        var start = Math.Clamp(column - EchoContextBefore, 0, line.Length - MaxEchoedWidth);
        var end = start + MaxEchoedWidth;
        var prefix = start > 0 ? "..." : string.Empty;
        var suffix = end < line.Length ? "..." : string.Empty;
        return (prefix + line[start..end] + suffix, prefix.Length + column - start);
    }

    // Tabs are kept so the terminal aligns the caret whatever its tab width; every other character becomes a space.
    private static string CaretPadding(string shown, int caretAt)
    {
        var pad = new char[caretAt];
        for (var i = 0; i < caretAt; i++)
        {
            pad[i] = shown[i] == '\t' ? '\t' : ' ';
        }

        return new string(pad);
    }
}

/// <summary>
/// Parses Clang-style OpenCL build logs (as emitted by POCL, Intel, AMD and NVIDIA compilers).
/// </summary>
public static partial class BuildLogParser
{
    /// <summary>Parses <paramref name="log"/> and maps line numbers back into <paramref name="spec"/>'s source.</summary>
    public static IReadOnlyList<CompileDiagnostic> Parse(string log, KernelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(log);
        ArgumentNullException.ThrowIfNull(spec);
        var sourceLines = spec.Source.ReplaceLineEndings("\n").Split('\n');
        var result = new List<CompileDiagnostic>();
        foreach (var raw in log.ReplaceLineEndings("\n").Split('\n'))
        {
            var m = LocatedDiagnostic().Match(raw);
            if (!m.Success)
            {
                m = SeverityFirstDiagnostic().Match(raw);
            }

            if (m.Success)
            {
                var line = 0;
                var col = 0;
                string? text = null;
                if (int.TryParse(m.Groups["line"].Value, NumberStyles.None, CultureInfo.InvariantCulture, out var programLine))
                {
                    line = programLine - spec.PreludeLineCount;
                    if (m.Groups["col"].Success)
                    {
                        _ = int.TryParse(m.Groups["col"].Value, NumberStyles.None, CultureInfo.InvariantCulture, out col);
                    }

                    if (line >= 1 && line <= sourceLines.Length)
                    {
                        text = sourceLines[line - 1];
                    }
                    else
                    {
                        line = 0;
                        col = 0;
                    }
                }

                result.Add(new CompileDiagnostic(ParseSeverity(m.Groups["sev"].Value), line, col, m.Groups["msg"].Value.Trim(), text));
                continue;
            }

            var u = UnlocatedDiagnostic().Match(raw);
            if (u.Success)
            {
                result.Add(new CompileDiagnostic(ParseSeverity(u.Groups["sev"].Value), 0, 0, u.Groups["msg"].Value.Trim(), null));
            }
        }

        return result;
    }

    private static DiagnosticSeverity ParseSeverity(string s) => s.ToLowerInvariant() switch
    {
        "error" or "fatal error" => DiagnosticSeverity.Error,
        "warning" => DiagnosticSeverity.Warning,
        _ => DiagnosticSeverity.Note,
    };

    // The optional drive prefix lets Windows paths such as "C:\tmp\k.cl" keep their colon.
    [GeneratedRegex(@"^\s*(?<file>(?:[A-Za-z]:)?[^:\r\n]*?):(?<line>\d+):(?:(?<col>\d+):)?\s*(?<sev>fatal error|error|warning|note):\s*(?<msg>.*)$", RegexOptions.IgnoreCase)]
    private static partial Regex LocatedDiagnostic();

    // POCL prefixes the severity: "error: /tmp/kcache/tempfile.cl:4:12: message".
    [GeneratedRegex(@"^\s*(?<sev>fatal error|error|warning|note):\s*(?<file>(?:[A-Za-z]:)?[^:\r\n]*?):(?<line>\d+):(?:(?<col>\d+):)?\s*(?<msg>.*)$", RegexOptions.IgnoreCase)]
    private static partial Regex SeverityFirstDiagnostic();

    [GeneratedRegex(@"^\s*(?<sev>fatal error|error|warning):\s*(?<msg>.+)$", RegexOptions.IgnoreCase)]
    private static partial Regex UnlocatedDiagnostic();
}
