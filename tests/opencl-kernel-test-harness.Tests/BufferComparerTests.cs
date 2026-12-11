using System.Globalization;
using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class BufferComparerTests
{
    [Fact]
    public void IdenticalBuffers_Match()
    {
        float[] a = [1, 2, 3];
        var report = BufferComparer.Compare<float>(a, (float[])a.Clone());
        Assert.True(report.IsMatch);
        Assert.Equal(3, report.ComparedCount);
    }

    [Fact]
    public void ReportsFirstNDivergentIndices_InOrder()
    {
        var expected = new float[100];
        var actual = new float[100];
        for (var i = 0; i < 100; i++)
        {
            expected[i] = i;
            actual[i] = i % 7 == 3 ? i + 1 : i;
        }

        var report = BufferComparer.Compare<float>(expected, actual, Tolerance.Exact, maxReported: 3, bufferName: "out");
        Assert.False(report.IsMatch);
        Assert.Equal(14, report.MismatchCount);
        Assert.Equal([3L, 10L, 17L], report.FirstMismatches.Select(m => m.Index));
        Assert.Equal(1.0, report.MaxAbsoluteError);
        Assert.Contains("14 of 100 elements differ", report.Format());
        Assert.Contains("[10] expected 10, actual 11", report.Format());
    }

    [Fact]
    public void UlpTolerance_AcceptsRoundingNoise()
    {
        float[] expected = [1f, 100f, -3.5f];
        float[] actual = [MathF.BitIncrement(1f), MathF.BitDecrement(MathF.BitDecrement(100f)), -3.5f];
        Assert.True(BufferComparer.Compare<float>(expected, actual, Tolerance.Ulps(2)).IsMatch);
        var strict = BufferComparer.Compare<float>(expected, actual, Tolerance.Ulps(1));
        Assert.Equal(1, strict.MismatchCount);
        Assert.Equal(2, strict.MaxUlpDistance);
    }

    [Fact]
    public void LengthMismatch_IsStructuralError()
    {
        var report = BufferComparer.Compare<int>(new int[3], new int[4]);
        Assert.False(report.IsMatch);
        Assert.Contains("length mismatch", report.StructuralError);
    }

    [Fact]
    public void UntypedCompare_DetectsTypeMismatch()
    {
        var report = BufferComparer.Compare(new int[2], new float[2]);
        Assert.Contains("type mismatch", report.StructuralError);
    }

    [Fact]
    public void LargeLongs_AreComparedWithoutPrecisionLoss()
    {
        long[] expected = [long.MaxValue];
        long[] actual = [long.MaxValue - 1];
        var report = BufferComparer.Compare(expected, actual);
        Assert.Equal(1, report.MismatchCount);
        Assert.Equal(1, report.MaxUlpDistance);
    }

    [Fact]
    public void IntegerUlpTolerance_IsDistanceInSteps()
    {
        Assert.True(BufferComparer.Compare(new uint[] { 10 }, new uint[] { 12 }, Tolerance.Ulps(2)).IsMatch);
        Assert.False(BufferComparer.Compare(new byte[] { 0 }, new byte[] { 255 }, Tolerance.Ulps(254)).IsMatch);
    }

    [Fact]
    public void NaNInActual_IsReportedWithInfiniteUlps()
    {
        var report = BufferComparer.Compare(new double[] { 1, 2 }, new double[] { 1, double.NaN }, Tolerance.Abs(10));
        Assert.Equal(1, report.MismatchCount);
        Assert.Contains("ulps inf", report.Format());
    }

    [Fact]
    public void Float_PassingNaNPair_DoesNotInflateMaxima()
    {
        float[] expected = [1f, float.NaN];
        float[] actual = [MathF.BitIncrement(1f), float.NaN];
        var report = BufferComparer.Compare<float>(expected, actual, Tolerance.Ulps(2));
        Assert.True(report.IsMatch);
        Assert.Equal(1, report.MaxUlpDistance);
        Assert.Equal(MathF.BitIncrement(1f) - 1d, report.MaxAbsoluteError);

        var nanOnly = BufferComparer.Compare<float>([float.NaN], [float.NaN]);
        Assert.True(nanOnly.IsMatch);
        Assert.Equal(0, nanOnly.MaxUlpDistance);
        Assert.Equal(0, nanOnly.MaxAbsoluteError);
    }

    [Fact]
    public void Double_PassingNaNPair_DoesNotInflateMaxima()
    {
        double[] expected = [1d, double.NaN];
        double[] actual = [double.BitIncrement(1d), double.NaN];
        var report = BufferComparer.Compare<double>(expected, actual, Tolerance.Ulps(2));
        Assert.True(report.IsMatch);
        Assert.Equal(1, report.MaxUlpDistance);
        Assert.Equal(double.BitIncrement(1d) - 1d, report.MaxAbsoluteError);

        var nanOnly = BufferComparer.Compare<double>([double.NaN], [double.NaN]);
        Assert.True(nanOnly.IsMatch);
        Assert.Equal(0, nanOnly.MaxUlpDistance);
        Assert.Equal(0, nanOnly.MaxAbsoluteError);
    }

    [Fact]
    public void Half_PassingNaNPair_DoesNotInflateMaxima()
    {
        Half[] expected = [(Half)1, Half.NaN];
        Half[] actual = [Half.BitIncrement((Half)1), Half.NaN];
        var report = BufferComparer.Compare<Half>(expected, actual, Tolerance.Ulps(2));
        Assert.True(report.IsMatch);
        Assert.Equal(1, report.MaxUlpDistance);
        Assert.Equal((double)Half.BitIncrement((Half)1) - 1d, report.MaxAbsoluteError);

        var nanOnly = BufferComparer.Compare<Half>([Half.NaN], [Half.NaN]);
        Assert.True(nanOnly.IsMatch);
        Assert.Equal(0, nanOnly.MaxUlpDistance);
        Assert.Equal(0, nanOnly.MaxAbsoluteError);
    }

    [Fact]
    public void Float_IdenticalNaN_IsMismatchWhenNaNNotEqualToNaN()
    {
        var tolerance = Tolerance.Abs(1e9) with { NaNEqualsNaN = false };
        var report = BufferComparer.Compare<float>([float.NaN], [float.NaN], tolerance);
        Assert.False(report.IsMatch);
        Assert.Equal(1, report.MismatchCount);
        Assert.Equal(long.MaxValue, report.MaxUlpDistance);
    }

    [Fact]
    public void Double_IdenticalNaN_IsMismatchWhenNaNNotEqualToNaN()
    {
        var tolerance = Tolerance.Abs(1e9) with { NaNEqualsNaN = false };
        var report = BufferComparer.Compare<double>([double.NaN], [double.NaN], tolerance);
        Assert.False(report.IsMatch);
        Assert.Equal(1, report.MismatchCount);
    }

    [Fact]
    public void Half_IdenticalNaN_IsMismatchWhenNaNNotEqualToNaN()
    {
        var tolerance = Tolerance.Abs(1e9) with { NaNEqualsNaN = false };
        var report = BufferComparer.Compare<Half>([Half.NaN], [Half.NaN], tolerance);
        Assert.False(report.IsMatch);
        Assert.Equal(1, report.MismatchCount);
    }

    [Fact]
    public void Float_NaNAgainstNumber_AlwaysMismatches()
    {
        var tolerance = Tolerance.Abs(1e30);
        Assert.Equal(1, BufferComparer.Compare<float>([float.NaN], [1f], tolerance).MismatchCount);
        Assert.Equal(1, BufferComparer.Compare<float>([1f], [float.NaN], tolerance).MismatchCount);
    }

    [Fact]
    public void Double_NaNAgainstNumber_AlwaysMismatches()
    {
        var tolerance = Tolerance.Abs(1e30);
        Assert.Equal(1, BufferComparer.Compare<double>([double.NaN], [1d], tolerance).MismatchCount);
        Assert.Equal(1, BufferComparer.Compare<double>([1d], [double.NaN], tolerance).MismatchCount);
    }

    [Fact]
    public void Half_NaNAgainstNumber_AlwaysMismatches()
    {
        var tolerance = Tolerance.Abs(1e30);
        Assert.Equal(1, BufferComparer.Compare<Half>([Half.NaN], [(Half)1], tolerance).MismatchCount);
        Assert.Equal(1, BufferComparer.Compare<Half>([(Half)1], [Half.NaN], tolerance).MismatchCount);
    }

    [Fact]
    public void UnsupportedElementType_Throws()
    {
        Assert.Throws<NotSupportedException>(() => BufferComparer.Compare(new char[1], new char[1]));
    }

    [Fact]
    public void IsSupportedElementType_MatchesCompareBehaviour()
    {
        Type[] samples =
        [
            typeof(float), typeof(double), typeof(Half), typeof(int), typeof(uint), typeof(long), typeof(ulong),
            typeof(short), typeof(ushort), typeof(sbyte), typeof(byte),
            typeof(char), typeof(nint), typeof(decimal),
        ];
        Assert.Equal(14, samples.Length);

        foreach (var type in samples)
        {
            Array expected = Array.CreateInstance(type, 1);
            Array actual = Array.CreateInstance(type, 1);
            var threw = false;
            try
            {
                BufferComparer.Compare(expected, actual);
            }
            catch (NotSupportedException)
            {
                threw = true;
            }

            Assert.True(BufferComparer.IsSupportedElementType(type) == !threw, $"Predicate disagrees with Compare for {type.Name}.");
        }
    }

    [Fact]
    public void LargeLongs_AbsZero_StillMismatch()
    {
        long[] expected = [1L << 62];
        long[] actual = [(1L << 62) + 1];
        var report = BufferComparer.Compare<long>(expected, actual, Tolerance.Abs(0));
        Assert.Equal(1, report.MismatchCount);
        Assert.Equal(1.0, report.MaxAbsoluteError);
    }

    [Fact]
    public void LargeLongs_AbsTolerance_UsesExactDistance()
    {
        long[] expected = [1L << 62];
        long[] actual = [(1L << 62) + 3];
        Assert.True(BufferComparer.Compare<long>(expected, actual, Tolerance.Abs(3)).IsMatch);
        Assert.False(BufferComparer.Compare<long>(expected, actual, Tolerance.Abs(2)).IsMatch);
    }

    [Fact]
    public void ULong_MaxValueVsZero_Saturates()
    {
        var report = BufferComparer.Compare<ulong>([ulong.MaxValue], [0UL], Tolerance.Abs(1e18));
        Assert.Equal(1, report.MismatchCount);
        Assert.Equal(long.MaxValue, report.MaxUlpDistance);
    }

    [Fact]
    public void IntReport_PrintsExactValues()
    {
        var report = BufferComparer.Compare<int>([1234567890], [1234567891]);
        Assert.Contains("[0] expected 1234567890, actual 1234567891", report.Format());
    }

    [Fact]
    public void LongReport_PrintsExactValues()
    {
        var report = BufferComparer.Compare<long>([long.MaxValue], [long.MaxValue - 1]);
        Assert.Contains("expected 9223372036854775807, actual 9223372036854775806", report.Format());
    }

    [Fact]
    public void DoubleReport_PrintsRoundTripValues()
    {
        var report = BufferComparer.Compare<double>([1.0], [Math.BitIncrement(1.0)]);
        Assert.Contains("actual 1.0000000000000002", report.Format());
    }

    [Fact]
    public void FloatReport_Unchanged()
    {
        var expected = new float[11];
        var actual = new float[11];
        expected[10] = 10f;
        actual[10] = 11f;
        var report = BufferComparer.Compare<float>(expected, actual);
        Assert.Contains("[10] expected 10, actual 11", report.Format());
    }

    [Fact]
    public void Format_IsCultureInvariant()
    {
        var previous = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            var text = BufferComparer.Compare<float>([1f], [2.5f], Tolerance.Abs(0.5)).Format();
            Assert.Contains("abs<=0.5", text);
            Assert.Contains("actual 2.5", text);
            Assert.DoesNotMatch(@"\d,\d", text);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void Format_UsesOnlyLineFeeds()
    {
        var report = BufferComparer.Compare<int>([1, 2], [3, 4]);
        var text = report.Format();
        Assert.Contains("\n", text);
        Assert.DoesNotContain("\r", text);
    }
}
