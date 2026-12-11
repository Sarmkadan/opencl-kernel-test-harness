using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class MismatchReportFormatTests
{
    [Fact]
    public void ReportFirstZero_OmitsDivergentIndexHeader()
    {
        var expected = Enumerable.Range(0, 10).ToArray();
        var actual = expected.Select(v => v + 1).ToArray();

        var text = BufferComparer.Compare<int>(expected, actual, maxReported: 0, bufferName: "b").Format();

        Assert.DoesNotContain("divergent indices", text);
        Assert.Contains("10 of 10 elements differ", text);
    }

    [Fact]
    public void TinyFraction_IsNotRoundedToZeroPercent()
    {
        var expected = new float[1_000_000];
        var actual = (float[])expected.Clone();
        actual[500_000] = 1f;

        var text = BufferComparer.Compare<float>(expected, actual, maxReported: 1, bufferName: "b").Format();

        Assert.Contains("1 of 1000000 elements differ (<0.01%)", text);
        Assert.DoesNotContain("0.00%", text);
    }

    [Fact]
    public void MatchingBuffer_FormatsMatchLine()
    {
        float[] a = [1, 2, 3];

        var text = BufferComparer.Compare<float>(a, (float[])a.Clone(), bufferName: "b").Format();

        Assert.Equal("Buffer 'b': 3 elements match (exact).", text);
    }

    [Fact]
    public void StructuralError_FormatsOnlyTheError()
    {
        var text = BufferComparer.Compare<int>(new int[3], new int[4], bufferName: "b").Format();

        Assert.Equal("Buffer 'b': length mismatch: expected 3 elements, actual 4.", text);
    }
}
