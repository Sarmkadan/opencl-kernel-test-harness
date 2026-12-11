using System.Globalization;

namespace OpenClKernelTestHarness;

/// <summary>
/// Compares buffers element-wise using a <see cref="Tolerance"/>.
/// Supports <see cref="float"/>, <see cref="double"/>, <see cref="Half"/> and all primitive integer types.
/// </summary>
public static class BufferComparer
{
    /// <summary>Default number of divergent indices kept in a report.</summary>
    public const int DefaultMaxReported = 10;

    /// <summary>Compares two typed buffers.</summary>
    public static MismatchReport Compare<T>(
        ReadOnlySpan<T> expected,
        ReadOnlySpan<T> actual,
        Tolerance? tolerance = null,
        int maxReported = DefaultMaxReported,
        string bufferName = "buffer")
        where T : unmanaged
    {
        tolerance ??= Tolerance.Exact;
        ArgumentOutOfRangeException.ThrowIfNegative(maxReported);
        if (expected.Length != actual.Length)
        {
            return new MismatchReport(bufferName, tolerance, 0, 0, [], 0, 0,
                $"length mismatch: expected {expected.Length} elements, actual {actual.Length}.");
        }

        var element = ElementOps.For<T>();
        var isInteger = typeof(T) != typeof(float) && typeof(T) != typeof(double) && typeof(T) != typeof(Half);
        var first = new List<Mismatch>();
        long count = 0;
        double maxAbs = 0;
        long maxUlp = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            var e = expected[i];
            var a = actual[i];
            var ulp = element.Ulps(e, a);
            if (ulp == 0)
            {
                continue;
            }

            var ed = element.ToDouble(e);
            var ad = element.ToDouble(a);
            if (double.IsNaN(ed) || double.IsNaN(ad))
            {
                // NaN policy is decided solely by Tolerance; a passing NaN pair must not inflate the maxima.
                if (tolerance.Accepts(ed, ad, ulp))
                {
                    continue;
                }

                maxUlp = long.MaxValue;
                count++;
                if (first.Count < maxReported)
                {
                    first.Add(new Mismatch(i, ed, ad, double.NaN, ulp) { ExpectedText = ExactText(e), ActualText = ExactText(a) });
                }

                continue;
            }

            // Integers: the exact distance is the absolute error, so no rounding through double is involved.
            var abs = isInteger ? (double)ulp : Math.Abs(ed - ad);
            if (double.IsFinite(abs))
            {
                maxAbs = Math.Max(maxAbs, abs);
            }

            maxUlp = Math.Max(maxUlp, ulp);
            var accepted = isInteger ? tolerance.AcceptsInteger(ed, ad, ulp) : tolerance.Accepts(ed, ad, ulp);
            if (accepted)
            {
                continue;
            }

            count++;
            if (first.Count < maxReported)
            {
                first.Add(new Mismatch(i, ed, ad, abs, ulp) { ExpectedText = ExactText(e), ActualText = ExactText(a) });
            }
        }

        return new MismatchReport(bufferName, tolerance, expected.Length, count, first, maxAbs, maxUlp);
    }

    /// <summary>Compares two arrays whose element type is only known at runtime.</summary>
    public static MismatchReport Compare(
        Array expected,
        Array actual,
        Tolerance? tolerance = null,
        int maxReported = DefaultMaxReported,
        string bufferName = "buffer")
    {
        ArgumentNullException.ThrowIfNull(expected);
        ArgumentNullException.ThrowIfNull(actual);
        if (expected.GetType() != actual.GetType())
        {
            return new MismatchReport(bufferName, tolerance ?? Tolerance.Exact, 0, 0, [], 0, 0,
                $"type mismatch: expected {expected.GetType().Name}, actual {actual.GetType().Name}.");
        }

        return expected switch
        {
            float[] e => Compare<float>(e, (float[])actual, tolerance, maxReported, bufferName),
            double[] e => Compare<double>(e, (double[])actual, tolerance, maxReported, bufferName),
            Half[] e => Compare<Half>(e, (Half[])actual, tolerance, maxReported, bufferName),
            int[] e => Compare<int>(e, (int[])actual, tolerance, maxReported, bufferName),
            uint[] e => Compare<uint>(e, (uint[])actual, tolerance, maxReported, bufferName),
            long[] e => Compare<long>(e, (long[])actual, tolerance, maxReported, bufferName),
            ulong[] e => Compare<ulong>(e, (ulong[])actual, tolerance, maxReported, bufferName),
            short[] e => Compare<short>(e, (short[])actual, tolerance, maxReported, bufferName),
            ushort[] e => Compare<ushort>(e, (ushort[])actual, tolerance, maxReported, bufferName),
            sbyte[] e => Compare<sbyte>(e, (sbyte[])actual, tolerance, maxReported, bufferName),
            byte[] e => Compare<byte>(e, (byte[])actual, tolerance, maxReported, bufferName),
            _ => throw new NotSupportedException($"Element type {expected.GetType().GetElementType()?.Name} is not supported."),
        };
    }

    /// <summary>Returns <c>false</c> for enums and other unmanaged types that <see cref="Compare(Array, Array, Tolerance?, int, string)"/> cannot order.</summary>
    internal static bool IsSupportedElementType(Type type) =>
        type == typeof(float) || type == typeof(double) || type == typeof(Half)
        || type == typeof(int) || type == typeof(uint) || type == typeof(long) || type == typeof(ulong)
        || type == typeof(short) || type == typeof(ushort) || type == typeof(sbyte) || type == typeof(byte);

    private static string? ExactText<T>(T value) where T : unmanaged =>
        ((IFormattable)(object)value).ToString(null, CultureInfo.InvariantCulture);

    private abstract class ElementOps
    {
        public static ElementOps<T> For<T>() where T : unmanaged
        {
            object ops = typeof(T) switch
            {
                var t when t == typeof(float) => new FloatOps(),
                var t when t == typeof(double) => new DoubleOps(),
                var t when t == typeof(Half) => new HalfOps(),
                var t when t == typeof(int) => new IntegerOps<int>(v => v),
                var t when t == typeof(uint) => new IntegerOps<uint>(v => v),
                var t when t == typeof(long) => new IntegerOps<long>(v => v),
                var t when t == typeof(ulong) => new IntegerOps<ulong>(v => v),
                var t when t == typeof(short) => new IntegerOps<short>(v => v),
                var t when t == typeof(ushort) => new IntegerOps<ushort>(v => v),
                var t when t == typeof(sbyte) => new IntegerOps<sbyte>(v => v),
                var t when t == typeof(byte) => new IntegerOps<byte>(v => v),
                _ => throw new NotSupportedException($"Element type {typeof(T).Name} is not supported."),
            };
            return (ElementOps<T>)ops;
        }
    }

    private abstract class ElementOps<T> : ElementOps
    {
        public abstract double ToDouble(T value);

        public abstract long Ulps(T a, T b);
    }

    private sealed class FloatOps : ElementOps<float>
    {
        public override double ToDouble(float value) => value;

        public override long Ulps(float a, float b) => UlpMath.Distance(a, b);
    }

    private sealed class DoubleOps : ElementOps<double>
    {
        public override double ToDouble(double value) => value;

        public override long Ulps(double a, double b) => UlpMath.Distance(a, b);
    }

    private sealed class HalfOps : ElementOps<Half>
    {
        public override double ToDouble(Half value) => (double)value;

        public override long Ulps(Half a, Half b) => UlpMath.Distance(a, b);
    }

    private sealed class IntegerOps<T>(Func<T, Int128> widen) : ElementOps<T>
    {
        public override double ToDouble(T value) => (double)widen(value);

        public override long Ulps(T a, T b)
        {
            var d = Int128.Abs(widen(a) - widen(b));
            return d > long.MaxValue ? long.MaxValue : (long)d;
        }
    }
}
