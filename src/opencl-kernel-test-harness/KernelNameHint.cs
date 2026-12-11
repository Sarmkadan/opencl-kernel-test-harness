namespace OpenClKernelTestHarness;

/// <summary>
/// Explains a missing kernel name by listing the kernels the program actually defines and suggesting the closest one.
/// </summary>
internal static class KernelNameHint
{
    /// <summary>Largest edit distance at which a name is still offered as a suggestion.</summary>
    private const int MaxSuggestionDistance = 2;

    /// <summary>
    /// Describes a kernel name that is not among <paramref name="available"/>. The suggestion is the case-insensitive equal
    /// name when there is one, otherwise the name with the smallest Levenshtein distance (at most 2; the first in the list wins
    /// ties), otherwise none.
    /// </summary>
    /// <param name="requested">The name the caller asked for; may contain stray whitespace.</param>
    /// <param name="available">The kernel names the program defines. An empty list is reported as a program with no kernels.</param>
    public static string Describe(string requested, IReadOnlyList<string> available)
    {
        ArgumentNullException.ThrowIfNull(requested);
        ArgumentNullException.ThrowIfNull(available);

        if (available.Count == 0)
        {
            return $"Kernel '{requested}' not found. The program defines no kernels (check #ifdef guards and Define(...) values).";
        }

        var suggestion = Suggest(requested, available);
        var hint = suggestion is null ? string.Empty : $" Did you mean '{suggestion}'?";
        return $"Kernel '{requested}' not found. Available kernels: {string.Join(", ", available)}.{hint} (names are case-sensitive)";
    }

    private static string? Suggest(string requested, IReadOnlyList<string> available)
    {
        foreach (var name in available)
        {
            if (string.Equals(name, requested, StringComparison.OrdinalIgnoreCase))
            {
                return name;
            }
        }

        string? best = null;
        var bestDistance = MaxSuggestionDistance + 1;
        foreach (var name in available)
        {
            var distance = Levenshtein(requested, name);
            if (distance < bestDistance)
            {
                best = name;
                bestDistance = distance;
            }
        }

        return best;
    }

    private static int Levenshtein(string a, string b)
    {
        var previous = new int[b.Length + 1];
        var current = new int[b.Length + 1];
        for (var j = 0; j <= b.Length; j++)
        {
            previous[j] = j;
        }

        for (var i = 1; i <= a.Length; i++)
        {
            current[0] = i;
            for (var j = 1; j <= b.Length; j++)
            {
                var cost = a[i - 1] == b[j - 1] ? 0 : 1;
                current[j] = Math.Min(Math.Min(current[j - 1] + 1, previous[j] + 1), previous[j - 1] + cost);
            }

            (previous, current) = (current, previous);
        }

        return previous[b.Length];
    }
}
