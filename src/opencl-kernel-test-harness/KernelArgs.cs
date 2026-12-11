namespace OpenClKernelTestHarness;

/// <summary>
/// Argument view passed to a reference work-item delegate. Buffers are per-run copies shared by all work-items.
/// </summary>
public sealed class KernelArgs
{
    private readonly object[] _values;
    private readonly IReadOnlyList<KernelArg> _args;

    internal KernelArgs(IReadOnlyList<KernelArg> args, object[] values)
    {
        _args = args;
        _values = values;
    }

    /// <summary>Gets the number of arguments.</summary>
    public int Count => _values.Length;

    /// <summary>Returns the working copy of buffer argument <paramref name="index"/>.</summary>
    public T[] Buffer<T>(int index) where T : unmanaged
    {
        CheckIndex(index);
        return _values[index] is T[] array && array.GetType() == typeof(T[])
            ? array
            : throw new InvalidOperationException(
                $"Argument {index} is a {Describe(_args[index])}, not a buffer of {typeof(T).Name}.");
    }

    /// <summary>Returns the value of scalar argument <paramref name="index"/>.</summary>
    public T Scalar<T>(int index) where T : unmanaged
    {
        CheckIndex(index);
        return _values[index] is T value
            ? value
            : throw new InvalidOperationException(
                $"Argument {index} is a {Describe(_args[index])}, not a scalar of {typeof(T).Name}.");
    }

    private void CheckIndex(int index)
    {
        if ((uint)index >= (uint)_values.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index), $"Kernel has {_values.Length} arguments; index {index} is invalid.");
        }
    }

    private static string Describe(KernelArg arg)
        => (arg.GetType().IsGenericType && arg.GetType().GetGenericTypeDefinition() == typeof(BufferArg<>) ? "buffer of " : "scalar of ")
           + arg.ElementType.Name;
}
