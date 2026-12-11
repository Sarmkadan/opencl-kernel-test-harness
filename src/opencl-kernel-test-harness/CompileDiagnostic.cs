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
    /// <summary>Formats the diagnostic MSBuild-style with a caret under the column.</summary>
    public string Format(string sourceName)
    {
        var inv = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        var sev = Severity.ToString().ToLowerInvariant();
        sb.Append(Line > 0 ? string.Create(inv, $"{sourceName}({Line},{Column}): {sev}: {Message}") : $"{sourceName}: {sev}: {Message}");
        if (SourceLine is not null)
        {
            sb.Append('\n').Append("    ").Append(SourceLine);
            if (Column > 0)
            {
                sb.Append('\n').Append("    ").Append(new string(' ', Math.Min(Column - 1, SourceLine.Length))).Append('^');
            }
        }

        return sb.ToString();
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
