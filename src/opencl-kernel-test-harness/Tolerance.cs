using System.Globalization;

namespace OpenClKernelTestHarness;

/// <summary>
/// Element-wise comparison tolerance. A pair passes when it satisfies <em>any</em> configured criterion;
/// with no criteria configured, values must be bit-for-bit equal (NaN payloads aside).
/// </summary>
public sealed record Tolerance
{
    /// <summary>Exact equality.</summary>
    public static Tolerance Exact { get; } = new();

    /// <summary>Gets the maximum absolute difference, if any.</summary>
    public double? Absolute { get; init; }

    /// <summary>Gets the maximum difference relative to the larger magnitude of the pair, if any.</summary>
    public double? Relative { get; init; }

    /// <summary>Gets the maximum distance in units in the last place, if any.</summary>
    public long? MaxUlps { get; init; }

    /// <summary>Gets a value indicating whether two NaNs compare equal. Defaults to <c>true</c>.</summary>
    public bool NaNEqualsNaN { get; init; } = true;

    /// <summary>Creates an absolute tolerance.</summary>
    public static Tolerance Abs(double epsilon) => new() { Absolute = NonNegative(epsilon) };

    /// <summary>Creates a relative tolerance.</summary>
    public static Tolerance Rel(double fraction) => new() { Relative = NonNegative(fraction) };

    /// <summary>Creates a ULP tolerance.</summary>
    public static Tolerance Ulps(long ulps)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(ulps);
        return new() { MaxUlps = ulps };
    }

    /// <summary>Adds an absolute criterion (useful near zero where ULP and relative checks are too strict).</summary>
    public Tolerance OrAbs(double epsilon) => this with { Absolute = NonNegative(epsilon) };

    /// <summary>Adds a relative criterion.</summary>
    public Tolerance OrRel(double fraction) => this with { Relative = NonNegative(fraction) };

    /// <summary>Adds a ULP criterion.</summary>
    public Tolerance OrUlps(long ulps)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(ulps);
        return this with { MaxUlps = ulps };
    }

    /// <summary>Decides whether a pair of values matches, given their pre-computed ULP distance.</summary>
    internal bool Accepts(double expected, double actual, long ulpDistance)
    {
        if (double.IsNaN(expected) || double.IsNaN(actual))
        {
            return NaNEqualsNaN && double.IsNaN(expected) && double.IsNaN(actual);
        }

        if (ulpDistance == 0)
        {
            return true;
        }

        if (double.IsInfinity(expected) || double.IsInfinity(actual))
        {
            return false;
        }

        var diff = Math.Abs(expected - actual);
        if (Absolute is { } abs && diff <= abs)
        {
            return true;
        }

        if (Relative is { } rel && diff <= rel * Math.Max(Math.Abs(expected), Math.Abs(actual)))
        {
            return true;
        }

        return MaxUlps is { } ulps && ulpDistance <= ulps;
    }

    /// <summary>
    /// Decides whether an integer pair matches. <paramref name="exactDistance"/> is the exact difference of the
    /// two values, saturated to <see cref="long.MaxValue"/>; it is compared without rounding through <see cref="double"/>.
    /// </summary>
    internal bool AcceptsInteger(double expected, double actual, long exactDistance)
    {
        if (exactDistance == 0)
        {
            return true;
        }

        if (Absolute is { } abs && WithinThreshold(exactDistance, abs))
        {
            return true;
        }

        if (Relative is { } rel && WithinThreshold(exactDistance, rel * Math.Max(Math.Abs(expected), Math.Abs(actual))))
        {
            return true;
        }

        return MaxUlps is { } ulps && exactDistance <= ulps;
    }

    /// <inheritdoc />
    public override string ToString()
    {
        var parts = new List<string>();
        if (Absolute is { } a)
        {
            parts.Add($"abs<={a.ToString(CultureInfo.InvariantCulture)}");
        }

        if (Relative is { } r)
        {
            parts.Add($"rel<={r.ToString(CultureInfo.InvariantCulture)}");
        }

        if (MaxUlps is { } u)
        {
            parts.Add($"ulps<={u.ToString(CultureInfo.InvariantCulture)}");
        }

        return parts.Count == 0 ? "exact" : string.Join(" or ", parts);
    }

    // An integer distance d satisfies d <= threshold exactly when d <= floor(threshold).
    private static bool WithinThreshold(long distance, double threshold) =>
        threshold >= long.MaxValue || distance <= (long)Math.Floor(threshold);

    private static double NonNegative(double value)
    {
        if (double.IsNaN(value) || value < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(value), "Tolerances must be non-negative numbers.");
        }

        return value;
    }
}
