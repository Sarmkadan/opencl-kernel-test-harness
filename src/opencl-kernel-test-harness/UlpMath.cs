namespace OpenClKernelTestHarness;

/// <summary>
/// Units-in-the-last-place distance helpers for IEEE-754 values.
/// </summary>
public static class UlpMath
{
    /// <summary>
    /// Returns the number of representable floats between <paramref name="a"/> and <paramref name="b"/>.
    /// +0 and -0 are 0 apart; any NaN yields <see cref="long.MaxValue"/>.
    /// </summary>
    public static long Distance(float a, float b)
    {
        if (float.IsNaN(a) || float.IsNaN(b))
        {
            return long.MaxValue;
        }

        long ia = Ordered(BitConverter.SingleToInt32Bits(a));
        long ib = Ordered(BitConverter.SingleToInt32Bits(b));
        return Math.Abs(ia - ib);
    }

    /// <summary>
    /// Returns the number of representable doubles between <paramref name="a"/> and <paramref name="b"/>,
    /// saturated to <see cref="long.MaxValue"/>.
    /// </summary>
    public static long Distance(double a, double b)
    {
        if (double.IsNaN(a) || double.IsNaN(b))
        {
            return long.MaxValue;
        }

        Int128 ia = Ordered(BitConverter.DoubleToInt64Bits(a));
        Int128 ib = Ordered(BitConverter.DoubleToInt64Bits(b));
        var d = Int128.Abs(ia - ib);
        return d > long.MaxValue ? long.MaxValue : (long)d;
    }

    /// <summary>Returns the number of representable halves between two <see cref="Half"/> values.</summary>
    public static long Distance(Half a, Half b)
    {
        if (Half.IsNaN(a) || Half.IsNaN(b))
        {
            return long.MaxValue;
        }

        long ia = OrderedHalf(BitConverter.HalfToInt16Bits(a));
        long ib = OrderedHalf(BitConverter.HalfToInt16Bits(b));
        return Math.Abs(ia - ib);
    }

    private static long Ordered(int bits) => bits < 0 ? (long)int.MinValue - bits : bits;

    private static Int128 Ordered(long bits) => bits < 0 ? (Int128)long.MinValue - bits : bits;

    private static long OrderedHalf(short bits) => bits < 0 ? (long)short.MinValue - bits : bits;
}
