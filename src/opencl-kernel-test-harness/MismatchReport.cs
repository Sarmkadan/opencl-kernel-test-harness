using System.Globalization;
using System.Text;

namespace OpenClKernelTestHarness;

/// <summary>
/// One divergent element.
/// </summary>
/// <param name="Index">Element index in the buffer.</param>
/// <param name="Expected">Reference value.</param>
/// <param name="Actual">Value produced by the runner under test.</param>
/// <param name="AbsoluteError">Absolute difference.</param>
/// <param name="UlpDistance">Distance in units in the last place (saturated).</param>
public sealed record Mismatch(long Index, double Expected, double Actual, double AbsoluteError, long UlpDistance)
{
    /// <summary>
    /// Exact invariant text of the reference element, or <c>null</c> when not captured.
    /// <see cref="MismatchReport.Format"/> falls back to <c>G9</c> of <see cref="Expected"/> when it is <c>null</c>.
    /// </summary>
    public string? ExpectedText { get; init; }

    /// <summary>
    /// Exact invariant text of the element produced by the runner, or <c>null</c> when not captured.
    /// <see cref="MismatchReport.Format"/> falls back to <c>G9</c> of <see cref="Actual"/> when it is <c>null</c>.
    /// </summary>
    public string? ActualText { get; init; }
}

/// <summary>
/// Result of comparing one buffer: counts, worst errors and the first N divergent indices.
/// </summary>
public sealed class MismatchReport
{
    internal MismatchReport(
        string bufferName,
        Tolerance tolerance,
        long compared,
        long mismatchCount,
        IReadOnlyList<Mismatch> firstMismatches,
        double maxAbsoluteError,
        long maxUlpDistance,
        string? structuralError = null)
    {
        BufferName = bufferName;
        Tolerance = tolerance;
        ComparedCount = compared;
        MismatchCount = mismatchCount;
        FirstMismatches = firstMismatches;
        MaxAbsoluteError = maxAbsoluteError;
        MaxUlpDistance = maxUlpDistance;
        StructuralError = structuralError;
    }

    /// <summary>Gets the buffer name.</summary>
    public string BufferName { get; }

    /// <summary>Gets the tolerance that was applied.</summary>
    public Tolerance Tolerance { get; }

    /// <summary>Gets the number of elements compared.</summary>
    public long ComparedCount { get; }

    /// <summary>Gets the total number of mismatching elements.</summary>
    public long MismatchCount { get; }

    /// <summary>Gets the first N mismatches in index order.</summary>
    public IReadOnlyList<Mismatch> FirstMismatches { get; }

    /// <summary>Gets the largest finite absolute error over all elements.</summary>
    public double MaxAbsoluteError { get; }

    /// <summary>Gets the largest ULP distance over all elements.</summary>
    public long MaxUlpDistance { get; }

    /// <summary>Gets a description of a length or type mismatch, if the buffers could not be compared element-wise.</summary>
    public string? StructuralError { get; }

    /// <summary>Gets a value indicating whether the buffers match.</summary>
    public bool IsMatch => StructuralError is null && MismatchCount == 0;

    /// <summary>Formats the report for a test failure message.</summary>
    public string Format()
    {
        var inv = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        if (StructuralError is not null)
        {
            sb.Append(inv, $"Buffer '{BufferName}': {StructuralError}");
            return sb.ToString();
        }

        if (IsMatch)
        {
            sb.Append(inv, $"Buffer '{BufferName}': {ComparedCount} elements match ({Tolerance}).");
            return sb.ToString();
        }

        var pct = 100.0 * MismatchCount / ComparedCount;
        var pctText = pct >= 0.01 ? pct.ToString("F2", inv) : "<0.01";
        sb.Append(inv, $"Buffer '{BufferName}': {MismatchCount} of {ComparedCount} elements differ ({pctText}%) with tolerance {Tolerance}.");
        sb.Append(inv, $" Max abs error {MaxAbsoluteError:G9}, max ULP distance {FormatUlp(MaxUlpDistance)}.");
        if (FirstMismatches.Count > 0)
        {
            sb.Append('\n');
            sb.Append(inv, $"  First {FirstMismatches.Count} divergent indices:");
            sb.Append('\n');
            foreach (var m in FirstMismatches)
            {
                var expected = m.ExpectedText ?? m.Expected.ToString("G9", inv);
                var actual = m.ActualText ?? m.Actual.ToString("G9", inv);
                sb.Append(inv, $"    [{m.Index}] expected {expected}, actual {actual} (abs {m.AbsoluteError:G4}, ulps {FormatUlp(m.UlpDistance)})");
                sb.Append('\n');
            }
        }

        return sb.ToString().TrimEnd();
    }

    /// <inheritdoc />
    public override string ToString() => Format();

    private static string FormatUlp(long ulp) => ulp == long.MaxValue ? "inf" : ulp.ToString(CultureInfo.InvariantCulture);
}
