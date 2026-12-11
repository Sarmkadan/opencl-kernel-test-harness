using System.Text;
using System.Text.RegularExpressions;

namespace OpenClKernelTestHarness;

/// <summary>
/// Everything needed to build and launch a kernel: source, entry point, arguments, defines and build options.
/// </summary>
public sealed partial record KernelSpec
{
    /// <summary>Initializes a new instance of the <see cref="KernelSpec"/> class.</summary>
    public KernelSpec(string source, string entryPoint, IReadOnlyList<KernelArg> args)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(entryPoint);
        ArgumentNullException.ThrowIfNull(args);
        Source = source;
        EntryPoint = entryPoint;
        Args = args;
    }

    /// <summary>Gets the OpenCL C source as written by the user.</summary>
    public string Source { get; }

    /// <summary>Gets the kernel function name.</summary>
    public string EntryPoint { get; }

    /// <summary>Gets the positional arguments.</summary>
    public IReadOnlyList<KernelArg> Args { get; }

    /// <summary>Gets preprocessor defines emitted as a prelude before <see cref="Source"/>.</summary>
    public IReadOnlyDictionary<string, string> Defines { get; init; } = new Dictionary<string, string>();

    /// <summary>Gets extra options passed to <c>clBuildProgram</c>.</summary>
    public string BuildOptions { get; init; } = string.Empty;

    /// <summary>Gets the name used for the source in diagnostics (for example a file path).</summary>
    public string SourceName { get; init; } = "kernel.cl";

    /// <summary>Gets the number of lines the define prelude adds before the user source.</summary>
    public int PreludeLineCount => Defines.Count;

    /// <summary>Builds the full program text that is handed to the compiler.</summary>
    public string BuildProgramText()
    {
        var sb = new StringBuilder();
        foreach (var (name, value) in Defines)
        {
            try
            {
                ValidateDefine(name, value);
            }
            catch (ArgumentException ex)
            {
                throw new InvalidOperationException($"Invalid define '{name}': {ex.Message}", ex);
            }

            sb.Append("#define ").Append(name).Append(' ').Append(value.ReplaceLineEndings(" ")).Append('\n');
        }

        sb.Append(Source);
        return sb.ToString();
    }

    /// <summary>
    /// Rejects a define that cannot be emitted as exactly one prelude line: the name must be a plain identifier or a
    /// function-like macro head on one line, the value must be non-null, and it must not end in a line splice.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> or <paramref name="value"/> is <c>null</c>.</exception>
    /// <exception cref="ArgumentException">The name or value would break the prelude line structure.</exception>
    internal static void ValidateDefine(string name, string? value)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (!DefineName().IsMatch(name))
        {
            throw new ArgumentException(
                $"Define name '{name}' must be an identifier, optionally with a parameter list such as SQR(x), and must not contain line breaks.",
                nameof(name));
        }

        ArgumentNullException.ThrowIfNull(value);
        if (value.TrimEnd().EndsWith('\\'))
        {
            throw new ArgumentException(
                $"Value of define '{name}' ends with a backslash, which would splice the next source line into the macro.",
                nameof(value));
        }
    }

    /// <summary>
    /// Finds the first kernel function name in the source, or <c>null</c> when none is declared.
    /// </summary>
    public static string? DetectEntryPoint(string source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var match = KernelDeclaration().Match(StripComments(source));
        return match.Success ? match.Groups["name"].Value : null;
    }

    /// <summary>Returns every kernel function name declared in the source.</summary>
    public static IReadOnlyList<string> DetectEntryPoints(string source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return KernelDeclaration().Matches(StripComments(source)).Select(m => m.Groups["name"].Value).ToList();
    }

    /// <summary>
    /// Masks everything that cannot hold a kernel declaration: comments, string and character literals (their contents
    /// only) and the lines of <c>#if 0</c> regions. Masked text becomes spaces or is dropped line-wise, so kernels keep
    /// their order.
    /// </summary>
    private static string StripComments(string source) => RemoveDisabledBlocks(MaskCommentsAndLiterals(source));

    private static string MaskCommentsAndLiterals(string source)
    {
        var sb = new StringBuilder(source);
        var i = 0;
        while (i < source.Length)
        {
            var c = source[i];
            var next = i + 1 < source.Length ? source[i + 1] : '\0';
            if (c == '/' && next == '/')
            {
                var end = source.IndexOf('\n', i);
                end = end < 0 ? source.Length : end;
                Blank(sb, i, end);
                i = end;
            }
            else if (c == '/' && next == '*')
            {
                var close = source.IndexOf("*/", i + 2, StringComparison.Ordinal);
                var end = close < 0 ? source.Length : close + 2;
                Blank(sb, i, end);
                i = end;
            }
            else if (c == '"' || c == '\'')
            {
                // Literals end at the matching quote or at the line end (an unterminated literal is invalid C).
                var j = i + 1;
                while (j < source.Length && source[j] != c && source[j] != '\n')
                {
                    j += source[j] == '\\' && j + 1 < source.Length && source[j + 1] != '\n' ? 2 : 1;
                }

                Blank(sb, i + 1, Math.Min(j, source.Length));
                i = j < source.Length && source[j] == c ? j + 1 : j;
            }
            else
            {
                i++;
            }
        }

        return sb.ToString();
    }

    private static void Blank(StringBuilder sb, int start, int end)
    {
        for (var k = start; k < end; k++)
        {
            if (sb[k] != '\n')
            {
                sb[k] = ' ';
            }
        }
    }

    private static string RemoveDisabledBlocks(string text)
    {
        var lines = text.Split('\n');
        var disabledDepth = -1; // -1: live code; otherwise nesting depth inside an '#if 0' region
        for (var n = 0; n < lines.Length; n++)
        {
            var line = lines[n];
            if (disabledDepth < 0)
            {
                if (IfZeroDirective().IsMatch(line))
                {
                    disabledDepth = 0;
                    lines[n] = string.Empty;
                }

                continue;
            }

            lines[n] = string.Empty;
            if (ConditionalOpenDirective().IsMatch(line))
            {
                disabledDepth++;
            }
            else if (EndifDirective().IsMatch(line))
            {
                disabledDepth = disabledDepth == 0 ? -1 : disabledDepth - 1;
            }
            else if (ElseDirective().IsMatch(line) && disabledDepth == 0)
            {
                // The #else/#elif branch of an '#if 0' is live; it is not evaluated further.
                disabledDepth = -1;
            }
        }

        return string.Join('\n', lines);
    }

    [GeneratedRegex(@"\b(?:__kernel|kernel)\s+(?:__attribute__\s*\(\(.*?\)\)\s*)*void\s+(?:__attribute__\s*\(\(.*?\)\)\s*)*(?<name>[A-Za-z_]\w*)\s*\(", RegexOptions.Singleline)]
    private static partial Regex KernelDeclaration();

    [GeneratedRegex(@"\A\s*#\s*if\s+0\s*\z")]
    private static partial Regex IfZeroDirective();

    [GeneratedRegex(@"\A\s*#\s*(?:if|ifdef|ifndef)\b")]
    private static partial Regex ConditionalOpenDirective();

    [GeneratedRegex(@"\A\s*#\s*endif\b")]
    private static partial Regex EndifDirective();

    [GeneratedRegex(@"\A\s*#\s*(?:else|elif)\b")]
    private static partial Regex ElseDirective();

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z0-9_]*(\([A-Za-z0-9_, \t.]*\))?\z")]
    private static partial Regex DefineName();
}
