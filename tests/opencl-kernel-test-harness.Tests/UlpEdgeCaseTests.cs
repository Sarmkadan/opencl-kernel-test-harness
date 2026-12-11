using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class UlpEdgeCaseTests
{
    private const int Seed = 20261211;
    private const int RandomPairCount = 10_000;
    private const int MaxChainSteps = 50;

    // Quiet NaN: exponent all ones, top mantissa bit set.
    private static readonly float QuietNaN = BitConverter.Int32BitsToSingle(0x7FC00000);

    // Signalling NaN: exponent all ones, top mantissa bit clear, payload non-zero.
    private static readonly float SignallingNaN = BitConverter.Int32BitsToSingle(0x7F800001);

    private static readonly float NegativeQuietNaN = BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00000));
    private static readonly float NegativeSignallingNaN = BitConverter.Int32BitsToSingle(unchecked((int)0xFF800001));

    private static readonly float[] NaNVariants =
    [
        QuietNaN, SignallingNaN, NegativeQuietNaN, NegativeSignallingNaN, float.NaN, -float.NaN,
    ];

    // ---- Subnormal boundaries -------------------------------------------------------------

    [Fact]
    public void FloatEpsilon_IsOneUlpFromZero()
    {
        Assert.Equal(1, UlpMath.Distance(0.0f, float.Epsilon));
        Assert.Equal(1, UlpMath.Distance(-0.0f, float.Epsilon));
        Assert.Equal(2, UlpMath.Distance(-float.Epsilon, float.Epsilon));
    }

    [Fact]
    public void LargestFloatSubnormal_IsOneUlpFromSmallestNormal()
    {
        var smallestNormal = BitConverter.Int32BitsToSingle(0x00800000);
        var largestSubnormal = MathF.BitDecrement(smallestNormal);
        Assert.True(largestSubnormal < smallestNormal);
        Assert.Equal(1, UlpMath.Distance(largestSubnormal, smallestNormal));
        Assert.Equal(0x007FFFFF, UlpMath.Distance(0.0f, largestSubnormal));
    }

    [Fact]
    public void DoubleSubnormalBoundaries_MatchFloatStructure()
    {
        var largestSubnormal = BitConverter.Int64BitsToDouble(0x000FFFFFFFFFFFFF);
        Assert.Equal(1, UlpMath.Distance(largestSubnormal, BitConverter.Int64BitsToDouble(0x0010000000000000)));
        Assert.Equal(1, UlpMath.Distance(0.0, double.Epsilon));
        Assert.Equal(0x000FFFFFFFFFFFFF, UlpMath.Distance(0.0, largestSubnormal));
    }

    // ---- MaxValue against Infinity --------------------------------------------------------

    [Fact]
    public void FloatMaxValue_IsOneUlpFromPositiveInfinity()
    {
        Assert.Equal(1, UlpMath.Distance(float.MaxValue, float.PositiveInfinity));
    }

    [Fact]
    public void FloatMaxValue_AcrossToNegativeInfinity_CountsEveryStepOfTheGrid()
    {
        // +Inf and -Inf sit 2 * 0x7F800000 steps apart; MaxValue is one step short of +Inf.
        Assert.Equal(2L * 0x7F800000 - 1, UlpMath.Distance(float.MaxValue, float.NegativeInfinity));
        Assert.Equal(2L * 0x7F800000, UlpMath.Distance(float.PositiveInfinity, float.NegativeInfinity));
    }

    [Fact]
    public void FloatInfinityToNegativeMaxValue_IsOneUlp()
    {
        Assert.Equal(1, UlpMath.Distance(-float.MaxValue, float.NegativeInfinity));
    }

    [Fact]
    public void DoubleMaxValue_IsOneUlpFromPositiveInfinity()
    {
        Assert.Equal(1, UlpMath.Distance(double.MaxValue, double.PositiveInfinity));
    }

    // ---- Double saturation ----------------------------------------------------------------

    [Fact]
    public void DoubleInfinities_SaturateToLongMaxValue()
    {
        // 2 * 0x7FF0000000000000 does not fit in a long, so the exact distance must saturate.
        Assert.Equal(long.MaxValue, UlpMath.Distance(double.NegativeInfinity, double.PositiveInfinity));
        Assert.Equal(long.MaxValue, UlpMath.Distance(double.PositiveInfinity, double.NegativeInfinity));
    }

    [Fact]
    public void DoubleExtremes_SaturateToLongMaxValue()
    {
        Assert.Equal(long.MaxValue, UlpMath.Distance(double.MaxValue, -double.MaxValue));
        Assert.Equal(long.MaxValue, UlpMath.Distance(double.MaxValue, double.NegativeInfinity));
        Assert.Equal(long.MaxValue, UlpMath.Distance(double.MinValue, double.MaxValue));
    }

    [Fact]
    public void DoubleAcrossZero_StaysExactBelowSaturation()
    {
        Assert.Equal(2, UlpMath.Distance(-double.Epsilon, double.Epsilon));
        Assert.Equal(1, UlpMath.Distance(-0.0, double.Epsilon));
        Assert.Equal(0, UlpMath.Distance(-0.0, 0.0));
    }

    // ---- NaN payloads ----------------------------------------------------------------------

    [Fact]
    public void FloatNaNPayloads_AllYieldLongMaxValue()
    {
        foreach (var nan in NaNVariants)
        {
            Assert.True(float.IsNaN(nan));
            Assert.Equal(long.MaxValue, UlpMath.Distance(nan, 1.0f));
            Assert.Equal(long.MaxValue, UlpMath.Distance(1.0f, nan));
            Assert.Equal(long.MaxValue, UlpMath.Distance(nan, float.NegativeInfinity));
            Assert.Equal(long.MaxValue, UlpMath.Distance(nan, nan));
        }
    }

    [Fact]
    public void DoubleNaNPayloads_YieldLongMaxValue()
    {
        var signalling = BitConverter.Int64BitsToDouble(0x7FF0000000000001);
        var negativeQuiet = BitConverter.Int64BitsToDouble(unchecked((long)0xFFF8000000000000));
        foreach (var nan in new[] { signalling, negativeQuiet, double.NaN })
        {
            Assert.True(double.IsNaN(nan));
            Assert.Equal(long.MaxValue, UlpMath.Distance(nan, 0.0));
            Assert.Equal(long.MaxValue, UlpMath.Distance(0.0, nan));
        }
    }

    [Fact]
    public void NaNPayloads_CompareEqualOnlyWhenNaNEqualityIsEnabled()
    {
        foreach (var nan in NaNVariants)
        {
            var ulp = UlpMath.Distance(nan, QuietNaN);
            Assert.True(Tolerance.Exact.Accepts(nan, QuietNaN, ulp));
            Assert.False((Tolerance.Exact with { NaNEqualsNaN = false }).Accepts(nan, QuietNaN, ulp));
            Assert.False(Tolerance.Abs(1e9).Accepts(nan, 1.0, ulp));
            Assert.False(Tolerance.Ulps(long.MaxValue).Accepts(nan, 1.0, ulp));
        }
    }

    // ---- Half ------------------------------------------------------------------------------

    [Fact]
    public void HalfEpsilon_IsOneUlpFromZero()
    {
        Assert.Equal(1, UlpMath.Distance(Half.Zero, Half.Epsilon));
        Assert.Equal(2, UlpMath.Distance(-Half.Epsilon, Half.Epsilon));
        Assert.Equal(0, UlpMath.Distance(Half.NegativeZero, Half.Zero));
    }

    [Fact]
    public void HalfLargestSubnormal_IsOneUlpFromSmallestNormal()
    {
        var smallestNormal = BitConverter.Int16BitsToHalf(0x0400);
        var largestSubnormal = Half.BitDecrement(smallestNormal);
        Assert.Equal(1, UlpMath.Distance(largestSubnormal, smallestNormal));
        Assert.Equal(0x03FF, UlpMath.Distance(Half.Zero, largestSubnormal));
    }

    [Fact]
    public void HalfMaxValue_IsOneUlpFromPositiveInfinity()
    {
        Assert.Equal(1, UlpMath.Distance(Half.MaxValue, Half.PositiveInfinity));
    }

    [Fact]
    public void HalfMaxValue_AcrossToNegativeInfinity_CountsEveryStep()
    {
        Assert.Equal(2L * 0x7C00 - 1, UlpMath.Distance(Half.MaxValue, Half.NegativeInfinity));
    }

    [Fact]
    public void HalfNaNPayloads_YieldLongMaxValue()
    {
        var halfNaN = BitConverter.Int16BitsToHalf(0x7C01);
        var negativeHalfNaN = BitConverter.Int16BitsToHalf(unchecked((short)0xFE00));
        Assert.Equal(long.MaxValue, UlpMath.Distance(halfNaN, Half.Zero));
        Assert.Equal(long.MaxValue, UlpMath.Distance(negativeHalfNaN, Half.NaN));
    }

    // ---- Tolerance.Accepts on the same edges ----------------------------------------------

    [Fact]
    public void Accepts_MaxValueAndInfinity_HonourUlpCriterion()
    {
        var ulp = UlpMath.Distance(float.MaxValue, float.PositiveInfinity);
        Assert.Equal(1, ulp);
        Assert.True(Tolerance.Ulps(1).Accepts(float.MaxValue, float.PositiveInfinity, ulp));
        Assert.False(Tolerance.Ulps(0).Accepts(float.MaxValue, float.PositiveInfinity, ulp));
    }

    [Fact]
    public void Accepts_InfinityVsFinite_IgnoresAbsoluteAndRelativeCriteria()
    {
        var ulp = UlpMath.Distance(double.MaxValue, double.PositiveInfinity);
        Assert.False(Tolerance.Rel(1).Accepts(double.PositiveInfinity, double.MaxValue, ulp));
        Assert.False(Tolerance.Abs(double.MaxValue).Accepts(double.PositiveInfinity, double.MaxValue, ulp));
    }

    [Fact]
    public void Accepts_SubnormalPairWithinAbsoluteEpsilon()
    {
        var ulp = UlpMath.Distance(0.0f, float.Epsilon);
        Assert.True(Tolerance.Abs(float.Epsilon).Accepts(0.0, float.Epsilon, ulp));
        Assert.False(Tolerance.Abs(0.0).Accepts(0.0, float.Epsilon, ulp));
        Assert.True(Tolerance.Ulps(1).Accepts(0.0, float.Epsilon, ulp));
    }

    [Fact]
    public void Accepts_HalfEpsilonAndMaxValue_UseTheirOwnGrid()
    {
        var epsilon = (double)Half.Epsilon;
        Assert.True(Tolerance.Ulps(1).Accepts(0.0, epsilon, UlpMath.Distance(Half.Zero, Half.Epsilon)));

        var maxToInf = UlpMath.Distance(Half.MaxValue, Half.PositiveInfinity);
        Assert.True(Tolerance.Ulps(1).Accepts((double)Half.MaxValue, double.PositiveInfinity, maxToInf));
    }

    // ---- Property-style checks (fixed seed) ------------------------------------------------

    [Fact]
    public void Distance_IsSymmetric_OverRandomFloatPairs()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < RandomPairCount; i++)
        {
            var a = RandomFloat(rng);
            var b = RandomFloat(rng);
            Assert.Equal(UlpMath.Distance(a, b), UlpMath.Distance(b, a));
        }
    }

    [Fact]
    public void Distance_OfBitIncrementChain_EqualsStepCount()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < RandomPairCount; i++)
        {
            var a = RandomFloat(rng);
            if (float.IsNaN(a))
            {
                continue;
            }

            var b = a;
            for (var k = 1; k <= MaxChainSteps; k++)
            {
                b = MathF.BitIncrement(b);
                if (!float.IsFinite(b))
                {
                    break;
                }

                Assert.Equal(k, UlpMath.Distance(a, b));
            }
        }
    }

    [Fact]
    public void Distance_OfBitIncrementChain_CrossesZeroExactly()
    {
        // Negative floats holding n ulps of magnitude (n = 0 is -0.0), walked up through zero into the positives.
        for (var n = 0; n <= MaxChainSteps; n++)
        {
            var a = BitConverter.Int32BitsToSingle(unchecked((int)(0x80000000u | (uint)n)));
            var b = a;
            for (var k = 1; k <= 2 * MaxChainSteps; k++)
            {
                b = MathF.BitIncrement(b);
                Assert.Equal(k, UlpMath.Distance(a, b));
            }
        }
    }

    private static float RandomFloat(Random rng) => BitConverter.Int32BitsToSingle(unchecked((int)rng.NextInt64()));
}
