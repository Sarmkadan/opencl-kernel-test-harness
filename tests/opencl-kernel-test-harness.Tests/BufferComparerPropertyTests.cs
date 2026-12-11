using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

// Seeded randomised checks of BufferComparer invariants. The oracle below knows how every pair was
// constructed and never calls Tolerance.Accepts, UlpMath or BufferComparer.
public class BufferComparerPropertyTests
{
    private const int Seed = 20240917;
    private const int Iterations = 200;
    private const int MaxLength = 300;

    private enum Kind
    {
        Equal,
        Steps,
        LargeOffset,
        SignFlip,
        Doubled,
    }

    // Ulps is the exact ULP distance for Steps pairs (0 for Equal); unused for the other kinds.
    private readonly record struct Pair(float Expected, float Actual, Kind Kind, int Ulps);

    [Fact]
    public void MismatchCount_MatchesOracle_ForExact()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var report = Compare(pairs, Tolerance.Exact);
            var context = Context(i, pairs);

            Check((long)pairs.Length, report.ComparedCount, context + " ComparedCount");
            Check((long)pairs.Count(p => !AcceptedByExact(p)), report.MismatchCount, context + " MismatchCount");
        }
    }

    [Fact]
    public void MismatchCount_MatchesOracle_ForUlps()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var m = rng.Next(0, 11);
            var report = Compare(pairs, Tolerance.Ulps(m));
            var context = Context(i, pairs) + $" m={m}";

            Check((long)pairs.Count(p => !AcceptedByUlps(p, m)), report.MismatchCount, context + " MismatchCount");
        }
    }

    [Fact]
    public void MismatchCount_MatchesOracle_ForAbs()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var eps = ChooseEpsilon(rng, pairs);
            var report = Compare(pairs, Tolerance.Abs(eps));
            var context = Context(i, pairs) + $" eps={eps:R}";

            Check((long)pairs.Count(p => !AcceptedByAbs(p, eps)), report.MismatchCount, context + " MismatchCount");
        }
    }

    [Fact]
    public void FirstMismatches_AreLowestIndicesInOrder()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var maxReported = rng.Next(0, 21);
            var useExact = i % 2 == 0;
            var m = rng.Next(0, 11);
            var tolerance = useExact ? Tolerance.Exact : Tolerance.Ulps(m);
            var report = Compare(pairs, tolerance, maxReported);
            var context = Context(i, pairs) + $" maxReported={maxReported} tolerance={tolerance}";

            var expectedIndices = Enumerable.Range(0, pairs.Length)
                .Where(j => useExact ? !AcceptedByExact(pairs[j]) : !AcceptedByUlps(pairs[j], m))
                .Take(maxReported)
                .Select(j => (long)j)
                .ToArray();
            var actualIndices = report.FirstMismatches.Select(x => x.Index).ToArray();

            Check(expectedIndices.Length, actualIndices.Length, context + " FirstMismatches.Count");
            Check(true, expectedIndices.SequenceEqual(actualIndices), context + " indices");
            for (var k = 1; k < actualIndices.Length; k++)
            {
                Check(true, actualIndices[k - 1] < actualIndices[k], context + " strictly increasing");
            }
        }
    }

    [Fact]
    public void MaxReportedZero_KeepsCountDropsList()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var m = rng.Next(0, 11);
            var report = Compare(pairs, Tolerance.Ulps(m), maxReported: 0);
            var context = Context(i, pairs) + $" m={m}";

            Check((long)pairs.Count(p => !AcceptedByUlps(p, m)), report.MismatchCount, context + " MismatchCount");
            Check(0, report.FirstMismatches.Count, context + " FirstMismatches.Count");
        }
    }

    [Fact]
    public void NegativeMaxReported_Throws()
    {
        var rng = new Random(Seed);
        float[] expected = [1f, 2f];
        float[] actual = [1f, 3f];
        for (var i = 0; i < Iterations; i++)
        {
            var negative = -rng.Next(1, int.MaxValue);
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                BufferComparer.Compare<float>(expected, actual, Tolerance.Exact, negative));
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                BufferComparer.Compare((Array)expected, (Array)actual, Tolerance.Exact, negative));
        }
    }

    [Fact]
    public void ComparedCount_EqualsLength_IncludingEmptyBuffers()
    {
        var empty = BufferComparer.Compare<float>(Array.Empty<float>(), Array.Empty<float>());
        Assert.True(empty.IsMatch);
        Assert.Equal(0, empty.ComparedCount);

        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var report = Compare(pairs, Tolerance.Ulps(rng.Next(0, 11)));
            Check((long)pairs.Length, report.ComparedCount, Context(i, pairs) + " ComparedCount");
        }
    }

    [Fact]
    public void SelfComparison_AlwaysMatches()
    {
        float[] specials = [0.0f, -0.0f, float.PositiveInfinity, float.NegativeInfinity, float.MaxValue, -float.MaxValue];
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var length = LengthFor(rng, i);
            var buffer = new float[length];
            for (var j = 0; j < length; j++)
            {
                buffer[j] = rng.Next(3) == 0 ? specials[rng.Next(specials.Length)] : RandomFinite(rng);
            }

            var report = BufferComparer.Compare<float>(buffer, buffer, Tolerance.Exact);
            var context = $"seed {Seed}, iteration {i}, length {length}";
            Check(true, report.IsMatch, context + " IsMatch");
            Check(0L, report.MismatchCount, context + " MismatchCount");
            Check((long)length, report.ComparedCount, context + " ComparedCount");
        }
    }

    [Fact]
    public void Swap_PreservesMismatchCount()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var m = rng.Next(0, 11);
            var eps = ChooseEpsilon(rng, pairs);
            var swapped = pairs.Select(p => p with { Expected = p.Actual, Actual = p.Expected }).ToArray();
            var context = Context(i, pairs);

            foreach (var tolerance in new[] { Tolerance.Exact, Tolerance.Ulps(m), Tolerance.Abs(eps) })
            {
                var forward = Compare(pairs, tolerance);
                var backward = Compare(swapped, tolerance);
                Check(forward.MismatchCount, backward.MismatchCount, $"{context} swap tolerance={tolerance}");
            }
        }
    }

    [Fact]
    public void UntypedOverload_AgreesWithTyped()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var length = LengthFor(rng, i);
            var pairs = RandomPairs(rng, length);
            var tolerance = (i % 3) switch
            {
                0 => Tolerance.Exact,
                1 => Tolerance.Ulps(rng.Next(0, 11)),
                _ => Tolerance.Abs(rng.NextDouble() * 1000),
            };
            var maxReported = rng.Next(0, 21);
            var context = Context(i, pairs) + $" tolerance={tolerance}";

            var floatExpected = pairs.Select(p => p.Expected).ToArray();
            var floatActual = pairs.Select(p => p.Actual).ToArray();
            AssertSameReport(
                BufferComparer.Compare<float>(floatExpected, floatActual, tolerance, maxReported),
                BufferComparer.Compare((Array)floatExpected, (Array)floatActual, tolerance, maxReported),
                context + " float");

            var doubleExpected = pairs.Select(p => (double)p.Expected).ToArray();
            var doubleActual = pairs.Select(p => (double)p.Actual).ToArray();
            AssertSameReport(
                BufferComparer.Compare<double>(doubleExpected, doubleActual, tolerance, maxReported),
                BufferComparer.Compare((Array)doubleExpected, (Array)doubleActual, tolerance, maxReported),
                context + " double");

            var intExpected = new int[length];
            var intActual = new int[length];
            for (var j = 0; j < length; j++)
            {
                intExpected[j] = rng.Next(-1000, 1000);
                intActual[j] = intExpected[j] + rng.Next(-5, 6);
            }

            AssertSameReport(
                BufferComparer.Compare<int>(intExpected, intActual, tolerance, maxReported),
                BufferComparer.Compare((Array)intExpected, (Array)intActual, tolerance, maxReported),
                context + " int");
        }
    }

    [Fact]
    public void IntBuffers_ExactAndStepTolerance()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var length = LengthFor(rng, i);
            var expected = new int[length];
            var actual = new int[length];
            for (var j = 0; j < length; j++)
            {
                expected[j] = rng.Next(-1_000_000_000, 1_000_000_000);
                actual[j] = expected[j] + rng.Next(-300, 301);
            }

            var m = rng.Next(0, 301);
            var context = $"seed {Seed}, iteration {i}, length {length}, m={m}";
            var deltas = Enumerable.Range(0, length).Select(j => Math.Abs((long)actual[j] - expected[j])).ToArray();

            var exact = BufferComparer.Compare<int>(expected, actual, Tolerance.Exact, maxReported: length);
            Check((long)deltas.Count(d => d != 0), exact.MismatchCount, context + " Exact MismatchCount");

            var report = BufferComparer.Compare<int>(expected, actual, Tolerance.Ulps(m), maxReported: length);
            var expectedIndices = Enumerable.Range(0, length).Where(j => deltas[j] > m).Select(j => (long)j).ToArray();
            Check((long)expectedIndices.Length, report.MismatchCount, context + " MismatchCount");
            Check(true, expectedIndices.SequenceEqual(report.FirstMismatches.Select(x => x.Index)), context + " indices");
        }
    }

    [Fact]
    public void BufferName_IsCarried()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            var name = $"buf-{rng.Next()}";
            var pairs = RandomPairs(rng, LengthFor(rng, i));
            var report = BufferComparer.Compare<float>(
                pairs.Select(p => p.Expected).ToArray(),
                pairs.Select(p => p.Actual).ToArray(),
                Tolerance.Exact,
                bufferName: name);
            Check(name, report.BufferName, Context(i, pairs) + " BufferName");

            var structural = BufferComparer.Compare<float>(new float[1], new float[2], bufferName: name);
            Check(name, structural.BufferName, Context(i, pairs) + " BufferName (structural)");
        }
    }

    [Fact]
    public void LengthMismatch_NeverThrows_AndReportsStructuralError()
    {
        var rng = new Random(Seed);
        for (var i = 0; i < Iterations; i++)
        {
            int lengthA;
            int lengthB;
            if (i == 0)
            {
                lengthA = 0;
                lengthB = rng.Next(1, MaxLength + 1);
            }
            else if (i == 1)
            {
                lengthA = rng.Next(1, MaxLength + 1);
                lengthB = 0;
            }
            else
            {
                lengthA = rng.Next(0, MaxLength + 1);
                do
                {
                    lengthB = rng.Next(0, MaxLength + 1);
                }
                while (lengthB == lengthA);
            }

            var context = $"seed {Seed}, iteration {i}, lengths {lengthA}/{lengthB}";
            var report = BufferComparer.Compare<float>(new float[lengthA], new float[lengthB], Tolerance.Ulps(2));
            Check(false, report.IsMatch, context + " IsMatch");
            Check(true, report.StructuralError is not null && report.StructuralError.Contains("length mismatch"), context + " StructuralError");
            Check(0L, report.ComparedCount, context + " ComparedCount");
        }
    }

    // ---- oracle -------------------------------------------------------------------------------

    // Exact accepts only bit-identical pairs, which are exactly the Equal construction.
    private static bool AcceptedByExact(Pair p) => p.Kind == Kind.Equal;

    // Ulps(m) accepts Equal and Steps pairs with k <= m; sign flips, doublings and large offsets are far beyond 10 ULPs.
    private static bool AcceptedByUlps(Pair p, int m) => p.Kind switch
    {
        Kind.Equal => true,
        Kind.Steps => p.Ulps <= m,
        _ => false,
    };

    private static bool AcceptedByAbs(Pair p, double eps) => Math.Abs((double)p.Expected - (double)p.Actual) <= eps;

    // ---- generators ---------------------------------------------------------------------------

    private static int LengthFor(Random rng, int iteration) => iteration == 0 ? 0 : rng.Next(0, MaxLength + 1);

    private static float RandomFinite(Random rng)
    {
        var magnitude = 1e-3 * Math.Pow(1e9, rng.NextDouble()); // log-uniform in [1e-3, 1e6]
        return (float)(rng.Next(2) == 0 ? magnitude : -magnitude);
    }

    private static Pair RandomPair(Random rng)
    {
        var e = RandomFinite(rng);
        switch (rng.Next(5))
        {
            case 0:
                return new Pair(e, e, Kind.Equal, 0);
            case 1:
            {
                var steps = rng.Next(1, 9);
                var up = rng.Next(2) == 0;
                var a = e;
                for (var s = 0; s < steps; s++)
                {
                    a = up ? MathF.BitIncrement(a) : MathF.BitDecrement(a);
                }

                return new Pair(e, a, Kind.Steps, steps);
            }
            case 2:
            {
                // 64 ULPs of e in a random direction; far beyond every tolerance used here.
                var magnitude = MathF.Abs(e);
                var ulp = MathF.BitIncrement(magnitude) - magnitude;
                var offset = (rng.Next(2) == 0 ? 1 : -1) * 64 * ulp;
                return new Pair(e, e + offset, Kind.LargeOffset, 0);
            }
            case 3:
                return new Pair(e, -e, Kind.SignFlip, 0);
            default:
                return new Pair(e, 2 * e, Kind.Doubled, 0);
        }
    }

    private static Pair[] RandomPairs(Random rng, int length) =>
        Enumerable.Range(0, length).Select(_ => RandomPair(rng)).ToArray();

    // Picks an epsilon whose distance to every generated difference is more than 0.1% of its value.
    private static double ChooseEpsilon(Random rng, Pair[] pairs)
    {
        var diffs = pairs.Select(p => Math.Abs((double)p.Expected - (double)p.Actual)).ToArray();
        for (var attempt = 0; attempt < 1000; attempt++)
        {
            var eps = Math.Pow(10, -6 + 12 * rng.NextDouble());
            if (diffs.All(d => Math.Abs(d - eps) > 1e-3 * eps))
            {
                return eps;
            }
        }

        throw new InvalidOperationException("No epsilon far from the generated differences was found.");
    }

    private static MismatchReport Compare(Pair[] pairs, Tolerance tolerance, int maxReported = BufferComparer.DefaultMaxReported) =>
        BufferComparer.Compare<float>(
            pairs.Select(p => p.Expected).ToArray(),
            pairs.Select(p => p.Actual).ToArray(),
            tolerance,
            maxReported);

    // ---- assertions ---------------------------------------------------------------------------

    private static string Context(int iteration, Pair[] pairs) =>
        $"seed {Seed}, iteration {iteration}, length {pairs.Length}";

    private static void Check<T>(T expected, T actual, string context)
    {
        Assert.True(EqualityComparer<T>.Default.Equals(expected, actual),
            $"{context}: expected {expected}, actual {actual}");
    }

    private static void AssertSameReport(MismatchReport typed, MismatchReport untyped, string context)
    {
        Check(typed.ComparedCount, untyped.ComparedCount, context + " ComparedCount");
        Check(typed.MismatchCount, untyped.MismatchCount, context + " MismatchCount");
        Check(typed.StructuralError, untyped.StructuralError, context + " StructuralError");
        Check(true, typed.FirstMismatches.Select(x => x.Index).SequenceEqual(untyped.FirstMismatches.Select(x => x.Index)),
            context + " indices");
    }
}
