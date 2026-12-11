namespace OpenClKernelTestHarness;

/// <summary>
/// A one-, two- or three-dimensional index space with an optional work-group size.
/// </summary>
public sealed record NDRange
{
    private NDRange(long[] global, long[]? local)
    {
        global = (long[])global.Clone();
        local = (long[]?)local?.Clone();

        if (global.Length is < 1 or > 3)
        {
            throw new ArgumentException("An NDRange must have between 1 and 3 dimensions.", nameof(global));
        }

        foreach (var g in global)
        {
            if (g <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(global), "Global sizes must be positive.");
            }
        }

        if (local is not null)
        {
            if (local.Length != global.Length)
            {
                throw new ArgumentException("Local size must have the same dimensionality as the global size.", nameof(local));
            }

            for (var i = 0; i < local.Length; i++)
            {
                if (local[i] <= 0 || global[i] % local[i] != 0)
                {
                    throw new ArgumentException(
                        $"Local size {local[i]} does not evenly divide global size {global[i]} in dimension {i}.", nameof(local));
                }
            }
        }

        TotalWorkItems = CheckedProduct(global);
        Global = Array.AsReadOnly(global);
        Local = local is null ? null : Array.AsReadOnly(local);
    }

    private static long CheckedProduct(long[] sizes)
    {
        long total = 1;
        try
        {
            foreach (var size in sizes)
            {
                total = checked(total * size);
            }
        }
        catch (OverflowException)
        {
            throw new ArgumentOutOfRangeException(nameof(sizes), "total work-item count exceeds Int64");
        }

        return total;
    }

    /// <summary>Gets the global sizes per dimension.</summary>
    public IReadOnlyList<long> Global { get; }

    /// <summary>Gets the local (work-group) sizes, or <c>null</c> to let the runner choose.</summary>
    public IReadOnlyList<long>? Local { get; }

    /// <summary>Gets the number of dimensions.</summary>
    public int Dimensions => Global.Count;

    /// <summary>
    /// Gets the total number of work-items. The product is computed once at construction; ranges whose
    /// product exceeds <see cref="long.MaxValue"/> are rejected.
    /// </summary>
    public long TotalWorkItems { get; }

    /// <summary>
    /// Determines whether the other range has the same global sizes and the same local sizes. A missing local
    /// size equals only another missing local size, so <c>Of(8)</c> differs from <c>Of(8).WithLocal(1)</c>.
    /// </summary>
    public bool Equals(NDRange? other) =>
        other is not null
        && Global.SequenceEqual(other.Global)
        && (Local is null ? other.Local is null : other.Local is not null && Local.SequenceEqual(other.Local));

    /// <inheritdoc />
    public override int GetHashCode()
    {
        var hash = new HashCode();
        foreach (var g in Global)
        {
            hash.Add(g);
        }

        if (Local is not null)
        {
            foreach (var l in Local)
            {
                hash.Add(l);
            }
        }

        return hash.ToHashCode();
    }

    /// <inheritdoc />
    public override string ToString()
    {
        var global = string.Join("x", Global);
        return Local is null ? global : $"{global} (local {string.Join("x", Local)})";
    }

    /// <summary>Creates a 1D range.</summary>
    public static NDRange Of(long x) => new([x], null);

    /// <summary>Creates a 2D range.</summary>
    public static NDRange Of(long x, long y) => new([x, y], null);

    /// <summary>Creates a 3D range.</summary>
    public static NDRange Of(long x, long y, long z) => new([x, y, z], null);

    /// <summary>Returns a copy with the given work-group size.</summary>
    public NDRange WithLocal(params long[] local) => new(Global.ToArray(), local);

    /// <summary>Gets the effective local size in a dimension (1 when unspecified).</summary>
    public long LocalSize(int dimension) => Local is null ? 1 : Local[dimension];
}
