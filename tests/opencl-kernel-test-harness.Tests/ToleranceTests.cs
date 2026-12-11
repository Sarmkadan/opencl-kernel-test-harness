using System.Globalization;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class ToleranceTests
{
    private static void WithCulture(string name, Action action)
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo(name);
            action();
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void ToString_IsCultureInvariant()
    {
        WithCulture("de-DE", () =>
            Assert.Equal("abs<=0.5 or rel<=0.0015 or ulps<=1234567",
                Tolerance.Abs(0.5).OrRel(0.0015).OrUlps(1234567).ToString()));
    }

    [Fact]
    public void ToString_DoesNotRoundConfiguredValue()
    {
        Assert.Equal("abs<=1.23456789E-07", Tolerance.Abs(1.23456789e-7).ToString());
    }

    [Fact]
    public void ToString_Exact()
    {
        Assert.Equal("exact", Tolerance.Exact.ToString());
    }

    [Fact]
    public void ToString_ExistingFormatsUnchanged()
    {
        Assert.Equal("abs<=1E-06 or ulps<=2", Tolerance.Ulps(2).OrAbs(1e-6).ToString());
        Assert.Equal("abs<=1E-07 or ulps<=2", Tolerance.Ulps(2).OrAbs(1e-7).ToString());
    }

    [Fact]
    public void Exact_RejectsAnyDifference()
    {
        Assert.False(Tolerance.Exact.Accepts(1.0, MathF.BitIncrement(1.0f), 1));
        Assert.True(Tolerance.Exact.Accepts(2.5, 2.5, 0));
    }

    [Fact]
    public void Absolute_AcceptsWithinEpsilon()
    {
        var t = Tolerance.Abs(1e-3);
        Assert.True(t.Accepts(1.0, 1.0009, 999));
        Assert.False(t.Accepts(1.0, 1.0011, 999));
    }

    [Fact]
    public void Relative_ScalesWithMagnitude()
    {
        var t = Tolerance.Rel(1e-6);
        Assert.True(t.Accepts(1e9, 1e9 + 500, long.MaxValue));
        Assert.False(t.Accepts(1.0, 1.0 + 1e-5, long.MaxValue));
    }

    [Fact]
    public void Ulps_UsesProvidedDistance()
    {
        var t = Tolerance.Ulps(4);
        Assert.True(t.Accepts(1.0, 1.0000001, 4));
        Assert.False(t.Accepts(1.0, 1.0000001, 5));
    }

    [Fact]
    public void Combined_PassesWhenAnyCriterionHolds()
    {
        var t = Tolerance.Ulps(2).OrAbs(1e-6);
        Assert.True(t.Accepts(0.0, 5e-7, 100000));
        Assert.Equal("abs<=1E-06 or ulps<=2", t.ToString());
    }

    [Fact]
    public void NaN_MatchesNaNOnlyWhenConfigured()
    {
        Assert.True(Tolerance.Exact.Accepts(double.NaN, double.NaN, long.MaxValue));
        Assert.False((Tolerance.Exact with { NaNEqualsNaN = false }).Accepts(double.NaN, double.NaN, long.MaxValue));
        Assert.False(Tolerance.Abs(1e9).Accepts(double.NaN, 1.0, long.MaxValue));
    }

    [Fact]
    public void Infinity_NeverMatchesFiniteValue()
    {
        Assert.False(Tolerance.Rel(1).OrAbs(double.MaxValue).Accepts(double.PositiveInfinity, 1.0, 10));
        Assert.True(Tolerance.Exact.Accepts(double.NegativeInfinity, double.NegativeInfinity, 0));
    }

    [Fact]
    public void NegativeTolerances_AreRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Tolerance.Abs(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tolerance.Rel(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tolerance.Ulps(-1));
    }

    [Fact]
    public void With_Expression_RejectsNaNAbsolute()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Tolerance.Exact with { Absolute = double.NaN });
    }

    [Fact]
    public void With_Expression_RejectsNegativeUlps()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Tolerance.Exact with { MaxUlps = -5 });
    }

    [Fact]
    public void With_Expression_AcceptsNullToClearCriterion()
    {
        Assert.Equal(Tolerance.Exact, Tolerance.Abs(1) with { Absolute = null });
    }

    [Fact]
    public void ObjectInitializer_RejectsNegativeRelative()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Tolerance { Relative = -0.1 });
    }
}
