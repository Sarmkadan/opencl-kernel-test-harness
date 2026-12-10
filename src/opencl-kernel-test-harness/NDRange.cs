namespace OpenClKernelTestHarness;

/// <summary>
/// A one-, two- or three-dimensional index space with an optional work-group size.
/// </summary>
public sealed record NDRange
{
    private NDRange(long[] global, long[]? local)
    {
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

        Global = global;
        Local = local;
    }

    /// <summary>Gets the global sizes per dimension.</summary>
    public IReadOnlyList<long> Global { get; }

    /// <summary>Gets the local (work-group) sizes, or <c>null</c> to let the runner choose.</summary>
    public IReadOnlyList<long>? Local { get; }

    /// <summary>Gets the number of dimensions.</summary>
    public int Dimensions => Global.Count;

    /// <summary>Gets the total number of work-items.</summary>
    public long TotalWorkItems => Global.Aggregate(1L, (a, b) => a * b);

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
