using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class UlpMathTests
{
    [Fact]
    public void AdjacentFloats_AreOneUlpApart()
    {
        Assert.Equal(1, UlpMath.Distance(1.0f, MathF.BitIncrement(1.0f)));
    }

    [Fact]
    public void PositiveAndNegativeZero_AreZeroUlpsApart()
    {
        Assert.Equal(0, UlpMath.Distance(0.0f, -0.0f));
        Assert.Equal(0, UlpMath.Distance(0.0, -0.0));
    }

    [Fact]
    public void DistanceAcrossZero_CountsBothSides()
    {
        var tiny = float.Epsilon;
        Assert.Equal(2, UlpMath.Distance(-tiny, tiny));
    }

    [Fact]
    public void NaN_IsInfinitelyFar()
    {
        Assert.Equal(long.MaxValue, UlpMath.Distance(float.NaN, 1f));
        Assert.Equal(long.MaxValue, UlpMath.Distance(1.0, double.NaN));
    }

    [Fact]
    public void DoubleExtremes_Saturate()
    {
        Assert.True(UlpMath.Distance(double.MaxValue, -double.MaxValue) > 0);
        Assert.Equal(1, UlpMath.Distance(double.MaxValue, double.PositiveInfinity));
    }

    [Fact]
    public void HalfDistance_IsComputedOnHalfGrid()
    {
        var one = (Half)1.0f;
        Assert.Equal(1, UlpMath.Distance(one, Half.BitIncrement(one)));
    }
}
