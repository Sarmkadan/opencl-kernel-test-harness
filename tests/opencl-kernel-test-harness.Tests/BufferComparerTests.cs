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
    public void UnsupportedElementType_Throws()
    {
        Assert.Throws<NotSupportedException>(() => BufferComparer.Compare(new char[1], new char[1]));
    }
}
