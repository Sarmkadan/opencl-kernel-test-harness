namespace OpenClKernelTestHarness;

/// <summary>
/// The identity of one work-item, mirroring <c>get_global_id</c>, <c>get_local_id</c> and friends.
/// </summary>
public readonly record struct WorkItem
{
    private readonly long _gx, _gy, _gz;
    private readonly NDRange _range;

    internal WorkItem(NDRange range, long gx, long gy, long gz)
    {
        _range = range;
        _gx = gx;
        _gy = gy;
        _gz = gz;
    }

    /// <summary>Gets the number of dimensions (<c>get_work_dim</c>).</summary>
    public int WorkDim => _range.Dimensions;

    /// <summary>Equivalent to <c>get_global_id(dim)</c>.</summary>
    public long GlobalId(int dim = 0) => dim switch
    {
        0 => _gx,
        1 => _range.Dimensions > 1 ? _gy : 0,
        2 => _range.Dimensions > 2 ? _gz : 0,
        _ => 0,
    };

    /// <summary>Equivalent to <c>get_global_size(dim)</c>.</summary>
    public long GlobalSize(int dim = 0) => dim < _range.Dimensions ? _range.Global[dim] : 1;

    /// <summary>Equivalent to <c>get_local_size(dim)</c>.</summary>
    public long LocalSize(int dim = 0) => dim < _range.Dimensions ? _range.LocalSize(dim) : 1;

    /// <summary>Equivalent to <c>get_local_id(dim)</c>.</summary>
    public long LocalId(int dim = 0) => GlobalId(dim) % LocalSize(dim);

    /// <summary>Equivalent to <c>get_group_id(dim)</c>.</summary>
    public long GroupId(int dim = 0) => GlobalId(dim) / LocalSize(dim);

    /// <summary>Equivalent to <c>get_num_groups(dim)</c>.</summary>
    public long NumGroups(int dim = 0) => GlobalSize(dim) / LocalSize(dim);

    /// <summary>Gets the 1D global id as an <see cref="int"/> for convenient array indexing.</summary>
    public int X => checked((int)_gx);

    /// <summary>Gets the row-major linear global index.</summary>
    public long LinearId => _gx + (GlobalId(1) * GlobalSize(0)) + (GlobalId(2) * GlobalSize(0) * GlobalSize(1));
}
