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

    private double? _absolute;
    private double? _relative;
    private long? _maxUlps;

    /// <summary>Gets the maximum absolute difference, if any.</summary>
    public double? Absolute
    {
        get => _absolute;
        init => _absolute = NonNegative(value, nameof(Absolute));
    }

    /// <summary>Gets the maximum difference relative to the larger magnitude of the pair, if any.</summary>
    public double? Relative
    {
        get => _relative;
        init => _relative = NonNegative(value, nameof(Relative));
    }

    /// <summary>Gets the maximum distance in units in the last place, if any.</summary>
    public long? MaxUlps
    {
        get => _maxUlps;
        init => _maxUlps = NonNegative(value, nameof(MaxUlps));
    }

    /// <summary>Gets a value indicating whether two NaNs compare equal. Defaults to <c>true</c>.</summary>
    public bool NaNEqualsNaN { get; init; } = true;

    /// <summary>Creates an absolute tolerance.</summary>
    public static Tolerance Abs(double epsilon) => new() { Absolute = epsilon };

    /// <summary>Creates a relative tolerance.</summary>
    public static Tolerance Rel(double fraction) => new() { Relative = fraction };

    /// <summary>Creates a ULP tolerance.</summary>
    public static Tolerance Ulps(long ulps) => new() { MaxUlps = ulps };

    /// <summary>Adds an absolute criterion (useful near zero where ULP and relative checks are too strict).</summary>
    public Tolerance OrAbs(double epsilon) => this with { Absolute = epsilon };

    /// <summary>Adds a relative criterion.</summary>
    public Tolerance OrRel(double fraction) => this with { Relative = fraction };

    /// <summary>Adds a ULP criterion.</summary>
    public Tolerance OrUlps(long ulps) => this with { MaxUlps = ulps };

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

        // ULP distance is defined on the full grid, infinities included (MaxValue and +Infinity are one step apart).
        if (MaxUlps is { } ulps && ulpDistance <= ulps)
        {
            return true;
        }

        // Absolute and relative differences are meaningless against an infinity (Inf - x and rel * Inf both overflow).
        if (double.IsInfinity(expected) || double.IsInfinity(actual))
        {
            return false;
        }

        var diff = Math.Abs(expected - actual);
        if (Absolute is { } abs && diff <= abs)
        {
            return true;
        }

        return Relative is { } rel && diff <= rel * Math.Max(Math.Abs(expected), Math.Abs(actual));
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

    // Shared by every route that builds a tolerance (factories, `with`, object initializers): null means "no criterion".
    private static double? NonNegative(double? value, string name)
    {
        if (value is { } v && (double.IsNaN(v) || v < 0))
        {
            throw new ArgumentOutOfRangeException(name, "Tolerances must be non-negative numbers.");
        }

        return value;
    }

    private static long? NonNegative(long? value, string name)
    {
        if (value is { } v && v < 0)
        {
            throw new ArgumentOutOfRangeException(name, "Tolerances must be non-negative numbers.");
        }

        return value;
    }
}
