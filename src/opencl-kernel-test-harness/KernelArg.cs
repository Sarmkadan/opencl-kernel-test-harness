namespace OpenClKernelTestHarness;

/// <summary>
/// Describes how a kernel accesses a buffer argument.
/// </summary>
public enum BufferAccess
{
    /// <summary>The kernel only reads the buffer.</summary>
    ReadOnly,

    /// <summary>The kernel only writes the buffer; its contents are compared after the run.</summary>
    WriteOnly,

    /// <summary>The kernel reads and writes the buffer; its contents are compared after the run.</summary>
    ReadWrite,
}

/// <summary>
/// A single positional kernel argument.
/// </summary>
public abstract class KernelArg
{
    /// <summary>Gets the element type of the argument.</summary>
    public abstract Type ElementType { get; }

    /// <summary>Gets the optional display name used in reports.</summary>
    public string? Name { get; init; }

    /// <summary>Gets a value indicating whether this argument is a buffer that is compared after a run.</summary>
    internal virtual bool IsComparedOutput => false;

    /// <summary>
    /// Returns <c>false</c> when a read-only buffer's working copy no longer matches its input bitwise. Arguments that
    /// cannot be written by the kernel always return <c>true</c>.
    /// </summary>
    internal virtual bool IsUnchanged(object workingValue) => true;

    /// <summary>Creates the per-run value: a fresh array copy for buffers or the boxed value for scalars.</summary>
    internal abstract object CreateWorkingValue();

    /// <summary>Gets the raw bytes of a scalar argument, or <c>null</c> for buffers.</summary>
    internal virtual byte[]? GetScalarBytes() => null;

    /// <summary>Gets a display name for reports.</summary>
    internal string DisplayName(int index) => Name ?? $"arg{index}";
}

/// <summary>
/// Factory helpers for <see cref="BufferArg{T}"/>.
/// </summary>
public static class BufferArg
{
    /// <summary>Creates a read-only input buffer.</summary>
    public static BufferArg<T> In<T>(T[] data, string? name = null) where T : unmanaged
        => new(data, BufferAccess.ReadOnly) { Name = name };

    /// <summary>Creates a zero-initialised write-only output buffer with <paramref name="length"/> elements.</summary>
    public static BufferArg<T> Out<T>(int length, string? name = null) where T : unmanaged
        => new(new T[length], BufferAccess.WriteOnly) { Name = name };

    /// <summary>Creates a read-write buffer initialised from <paramref name="data"/>.</summary>
    public static BufferArg<T> InOut<T>(T[] data, string? name = null) where T : unmanaged
        => new(data, BufferAccess.ReadWrite) { Name = name };
}

/// <summary>
/// A global-memory buffer argument. The initial data is never mutated by runners; each run works on a copy.
/// </summary>
/// <typeparam name="T">Unmanaged element type matching the OpenCL C element type.</typeparam>
public sealed class BufferArg<T> : KernelArg where T : unmanaged
{
    /// <summary>Initializes a new instance of the <see cref="BufferArg{T}"/> class.</summary>
    public BufferArg(T[] data, BufferAccess access)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (data.Length == 0)
        {
            throw new ArgumentException("Buffers must contain at least one element.", nameof(data));
        }

        Data = data;
        Access = access;
    }

    /// <summary>Gets the initial contents of the buffer.</summary>
    public T[] Data { get; }

    /// <summary>Gets the access mode.</summary>
    public BufferAccess Access { get; }

    /// <summary>Gets a value indicating whether the buffer is compared after the run.</summary>
    public bool IsOutput => Access != BufferAccess.ReadOnly;

    /// <inheritdoc />
    public override Type ElementType => typeof(T);

    internal override bool IsComparedOutput => IsOutput;

    internal override object CreateWorkingValue() => (T[])Data.Clone();

    internal override bool IsUnchanged(object workingValue) =>
        Access != BufferAccess.ReadOnly
        || System.Runtime.InteropServices.MemoryMarshal.AsBytes(Data.AsSpan())
            .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(((T[])workingValue).AsSpan()));
}

/// <summary>
/// A by-value scalar argument.
/// </summary>
/// <typeparam name="T">Unmanaged scalar type.</typeparam>
public sealed class ScalarArg<T> : KernelArg where T : unmanaged
{
    /// <summary>Initializes a new instance of the <see cref="ScalarArg{T}"/> class.</summary>
    public ScalarArg(T value)
    {
        _value = value;
    }

    private readonly T _value;

    /// <summary>Gets the scalar value.</summary>
    public T Value => _value;

    /// <inheritdoc />
    public override Type ElementType => typeof(T);

    internal override object CreateWorkingValue() => Value;

    internal override byte[] GetScalarBytes() => System.Runtime.InteropServices.MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in _value)).ToArray();
}

/// <summary>
/// Factory helpers for <see cref="ScalarArg{T}"/>.
/// </summary>
public static class ScalarArg
{
    /// <summary>Creates a scalar argument.</summary>
    public static ScalarArg<T> Of<T>(T value, string? name = null) where T : unmanaged => new(value) { Name = name };
}
