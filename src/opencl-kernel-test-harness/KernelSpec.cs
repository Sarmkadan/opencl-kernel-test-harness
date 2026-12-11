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

    private static string StripComments(string source) => Comments().Replace(source, " ");

    [GeneratedRegex(@"\b(?:__kernel|kernel)\s+(?:__attribute__\s*\(\(.*?\)\)\s*)?void\s+(?<name>[A-Za-z_]\w*)\s*\(", RegexOptions.Singleline)]
    private static partial Regex KernelDeclaration();

    [GeneratedRegex(@"/\*.*?\*/|//[^\n]*", RegexOptions.Singleline)]
    private static partial Regex Comments();

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z0-9_]*(\([A-Za-z0-9_, \t.]*\))?\z")]
    private static partial Regex DefineName();
}
