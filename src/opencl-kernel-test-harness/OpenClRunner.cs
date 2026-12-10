using System.Runtime.InteropServices;
using System.Text;
using Silk.NET.OpenCL;

namespace OpenClKernelTestHarness;

/// <summary>
/// Device selection options for <see cref="OpenClRunner"/>.
/// </summary>
public sealed record OpenClDeviceOptions
{
    /// <summary>Gets the preferred device kind. Defaults to GPU.</summary>
    public OpenClDeviceKind Preferred { get; init; } = OpenClDeviceKind.Gpu;

    /// <summary>Gets a value indicating whether any other device kind may be used when the preferred one is absent.</summary>
    public bool AllowFallback { get; init; } = true;

    /// <summary>Gets an optional case-insensitive substring the platform name must contain (for example <c>"Portable"</c> for POCL).</summary>
    public string? PlatformNameContains { get; init; }
}

/// <summary>
/// Kind of OpenCL device.
/// </summary>
public enum OpenClDeviceKind
{
    /// <summary>Any device.</summary>
    Any,

    /// <summary>A GPU.</summary>
    Gpu,

    /// <summary>A CPU device (for example POCL).</summary>
    Cpu,

    /// <summary>An accelerator.</summary>
    Accelerator,
}

/// <summary>
/// Runs kernels on a real OpenCL device through Silk.NET.OpenCL.
/// </summary>
public sealed unsafe class OpenClRunner : KernelRunner
{
    private readonly CL _cl;
    private readonly nint _device;
    private readonly nint _context;
    private readonly nint _queue;
    private bool _disposed;

    private OpenClRunner(CL cl, nint device, string platformName, string deviceName, OpenClDeviceKind kind)
    {
        _cl = cl;
        _device = device;
        PlatformName = platformName;
        DeviceName = deviceName;
        DeviceKind = kind;
        int err;
        var dev = device;
        _context = _cl.CreateContext(null, 1, &dev, null, null, &err);
        Check(err, "clCreateContext");
        _queue = _cl.CreateCommandQueue(_context, device, CommandQueueProperties.None, &err);
        if (err != 0)
        {
            _cl.ReleaseContext(_context);
            Check(err, "clCreateCommandQueue");
        }
    }

    /// <summary>Gets the platform name.</summary>
    public string PlatformName { get; }

    /// <summary>Gets the device name.</summary>
    public string DeviceName { get; }

    /// <summary>Gets the kind of the selected device.</summary>
    public OpenClDeviceKind DeviceKind { get; }

    /// <inheritdoc />
    public override string Description => $"OpenCL {DeviceKind} '{DeviceName}' on '{PlatformName}'";

    /// <summary>Creates a runner on the best matching device, or throws <see cref="OpenClUnavailableException"/>.</summary>
    public static OpenClRunner Create(OpenClDeviceOptions? options = null)
    {
        if (TryCreate(out var runner, out var reason, options))
        {
            return runner;
        }

        throw new OpenClUnavailableException(reason);
    }

    /// <summary>Attempts to create a runner; never throws for a missing driver or device.</summary>
    public static bool TryCreate(out OpenClRunner runner, out string reason, OpenClDeviceOptions? options = null)
    {
        options ??= new OpenClDeviceOptions();
        runner = null!;
        CL cl;
        try
        {
            cl = CL.GetApi();
        }
        catch (Exception ex) when (ex is DllNotFoundException or FileNotFoundException or EntryPointNotFoundException or InvalidOperationException)
        {
            reason = $"OpenCL runtime not found: {ex.Message}";
            return false;
        }

        try
        {
            var candidates = EnumerateDevices(cl, options.PlatformNameContains);
            if (candidates.Count == 0)
            {
                reason = "No OpenCL devices found" + (options.PlatformNameContains is null ? "." : $" on platforms matching '{options.PlatformNameContains}'.");
                return false;
            }

            var pick = candidates.FirstOrDefault(c => options.Preferred == OpenClDeviceKind.Any || c.Kind == options.Preferred);
            if (pick.Device == 0 && options.AllowFallback)
            {
                pick = candidates[0];
            }

            if (pick.Device == 0)
            {
                reason = $"No OpenCL {options.Preferred} device found (available: {string.Join(", ", candidates.Select(c => $"{c.Kind} '{c.Name}'"))}).";
                return false;
            }

            runner = new OpenClRunner(cl, pick.Device, pick.Platform, pick.Name, pick.Kind);
            reason = string.Empty;
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or OpenClException)
        {
            reason = $"OpenCL initialisation failed: {ex.Message}";
            return false;
        }
    }

    /// <inheritdoc />
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var values = CreateWorkingValues(spec);
        var program = BuildProgram(spec);
        nint kernel = 0;
        var buffers = new nint[spec.Args.Count];
        var pins = new List<GCHandle>();
        try
        {
            int err;
            kernel = _cl.CreateKernel(program, spec.EntryPoint, &err);
            if (err != 0)
            {
                throw new KernelBuildException(spec, $"error: kernel '{spec.EntryPoint}' not found in program (clCreateKernel error {err})", err);
            }

            uint declaredArgs;
            Check(_cl.GetKernelInfo(kernel, KernelInfo.NumArgs, (nuint)sizeof(uint), &declaredArgs, null), "clGetKernelInfo");
            if (declaredArgs != spec.Args.Count)
            {
                throw new ArgumentException($"Kernel '{spec.EntryPoint}' declares {declaredArgs} arguments but {spec.Args.Count} were supplied.");
            }

            if (range.Local is { } workGroup)
            {
                CheckWorkGroupSize(spec, kernel, workGroup);
            }

            for (var i = 0; i < spec.Args.Count; i++)
            {
                var arg = spec.Args[i];
                if (values[i] is Array array)
                {
                    var handle = GCHandle.Alloc(array, GCHandleType.Pinned);
                    pins.Add(handle);
                    var bytes = (nuint)System.Buffer.ByteLength(array);
                    var flags = MemFlags.CopyHostPtr | (arg.IsComparedOutput ? MemFlags.ReadWrite : MemFlags.ReadOnly);
                    buffers[i] = _cl.CreateBuffer(_context, flags, bytes, (void*)handle.AddrOfPinnedObject(), &err);
                    Check(err, "clCreateBuffer");
                    var mem = buffers[i];
                    Check(_cl.SetKernelArg(kernel, (uint)i, (nuint)sizeof(nint), &mem), $"clSetKernelArg({i})");
                }
                else
                {
                    var bytes = ScalarBytes(arg);
                    fixed (byte* p = bytes)
                    {
                        Check(_cl.SetKernelArg(kernel, (uint)i, (nuint)bytes.Length, p), $"clSetKernelArg({i})");
                    }
                }
            }

            var dims = range.Dimensions;
            var global = stackalloc nuint[dims];
            var local = stackalloc nuint[dims];
            for (var d = 0; d < dims; d++)
            {
                global[d] = (nuint)range.Global[d];
                local[d] = (nuint)range.LocalSize(d);
            }

            Check(_cl.EnqueueNdrangeKernel(_queue, kernel, (uint)dims, null, global, range.Local is null ? null : local, 0, null, null), "clEnqueueNDRangeKernel");

            for (var i = 0; i < spec.Args.Count; i++)
            {
                if (spec.Args[i].IsComparedOutput)
                {
                    var array = (Array)values[i];
                    fixed (byte* dst = &MemoryMarshal.GetArrayDataReference(array))
                    {
                        Check(_cl.EnqueueReadBuffer(_queue, buffers[i], true, 0, (nuint)System.Buffer.ByteLength(array), dst, 0, null, null), "clEnqueueReadBuffer");
                    }
                }
            }

            Check(_cl.Finish(_queue), "clFinish");
            return CollectResult(spec, values);
        }
        finally
        {
            foreach (var b in buffers)
            {
                if (b != 0)
                {
                    _cl.ReleaseMemObject(b);
                }
            }

            foreach (var h in pins)
            {
                h.Free();
            }

            if (kernel != 0)
            {
                _cl.ReleaseKernel(kernel);
            }

            _cl.ReleaseProgram(program);
        }
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _cl.ReleaseCommandQueue(_queue);
        _cl.ReleaseContext(_context);
        if (disposing)
        {
            _cl.Dispose();
        }

        base.Dispose(disposing);
    }

    private nint BuildProgram(KernelSpec spec)
    {
        int err;
        var text = spec.BuildProgramText();
        var program = _cl.CreateProgramWithSource(_context, 1, [text], null, &err);
        Check(err, "clCreateProgramWithSource");
        var dev = _device;
        var buildErr = _cl.BuildProgram(program, 1, &dev, spec.BuildOptions, null, null);
        if (buildErr != 0)
        {
            var log = GetBuildLog(program);
            _cl.ReleaseProgram(program);
            throw new KernelBuildException(spec, log, buildErr);
        }

        return program;
    }

    private string GetBuildLog(nint program)
    {
        nuint size;
        if (_cl.GetProgramBuildInfo(program, _device, ProgramBuildInfo.BuildLog, 0, null, &size) != 0 || size == 0)
        {
            return string.Empty;
        }

        var buf = new byte[(int)size];
        fixed (byte* p = buf)
        {
            _cl.GetProgramBuildInfo(program, _device, ProgramBuildInfo.BuildLog, size, p, null);
        }

        return Encoding.UTF8.GetString(buf).TrimEnd('\0');
    }

    private void CheckWorkGroupSize(KernelSpec spec, nint kernel, IReadOnlyList<long> local)
    {
        nuint deviceMax;
        Check(_cl.GetDeviceInfo(_device, DeviceInfo.MaxWorkGroupSize, (nuint)sizeof(nuint), &deviceMax, null), "clGetDeviceInfo");
        nuint kernelMax;
        Check(_cl.GetKernelWorkGroupInfo(kernel, _device, KernelWorkGroupInfo.WorkGroupSize, (nuint)sizeof(nuint), &kernelMax, null), "clGetKernelWorkGroupInfo");

        long requested = 1;
        foreach (var size in local)
        {
            requested *= size;
        }

        var limit = Math.Min((ulong)deviceMax, (ulong)kernelMax);
        if ((ulong)requested > limit)
        {
            throw new ArgumentException(
                $"Local work-group size {requested} (local = {string.Join(" x ", local)}) exceeds the limit for kernel '{spec.EntryPoint}' on '{DeviceName}': " +
                $"CL_DEVICE_MAX_WORK_GROUP_SIZE is {deviceMax}, CL_KERNEL_WORK_GROUP_SIZE is {kernelMax}.");
        }
    }

    private static byte[] ScalarBytes(KernelArg arg)
        => arg.GetScalarBytes() ?? throw new NotSupportedException($"Unsupported argument type {arg.GetType().Name}.");

    private static List<(nint Device, string Platform, string Name, OpenClDeviceKind Kind)> EnumerateDevices(CL cl, string? platformFilter)
    {
        var result = new List<(nint, string, string, OpenClDeviceKind)>();
        uint numPlatforms;
        var err = cl.GetPlatformIDs(0, null, &numPlatforms);
        if (err != 0 || numPlatforms == 0)
        {
            return result;
        }

        var platforms = new nint[numPlatforms];
        fixed (nint* pp = platforms)
        {
            Check(cl.GetPlatformIDs(numPlatforms, pp, null), "clGetPlatformIDs");
        }

        foreach (var platform in platforms)
        {
            var pname = GetPlatformString(cl, platform, PlatformInfo.Name);
            if (platformFilter is not null && !pname.Contains(platformFilter, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            uint numDevices;
            if (cl.GetDeviceIDs(platform, DeviceType.All, 0, null, &numDevices) != 0 || numDevices == 0)
            {
                continue;
            }

            var devices = new nint[numDevices];
            fixed (nint* pd = devices)
            {
                Check(cl.GetDeviceIDs(platform, DeviceType.All, numDevices, pd, null), "clGetDeviceIDs");
            }

            foreach (var device in devices)
            {
                DeviceType type;
                Check(cl.GetDeviceInfo(device, DeviceInfo.Type, (nuint)sizeof(DeviceType), &type, null), "clGetDeviceInfo");
                var kind = type.HasFlag(DeviceType.Gpu) ? OpenClDeviceKind.Gpu
                    : type.HasFlag(DeviceType.Cpu) ? OpenClDeviceKind.Cpu
                    : type.HasFlag(DeviceType.Accelerator) ? OpenClDeviceKind.Accelerator
                    : OpenClDeviceKind.Any;
                result.Add((device, pname, GetDeviceString(cl, device, DeviceInfo.Name), kind));
            }
        }

        return result;
    }

    private static string GetPlatformString(CL cl, nint platform, PlatformInfo info)
    {
        nuint size;
        Check(cl.GetPlatformInfo(platform, info, 0, null, &size), "clGetPlatformInfo");
        var buf = new byte[(int)size];
        fixed (byte* p = buf)
        {
            Check(cl.GetPlatformInfo(platform, info, size, p, null), "clGetPlatformInfo");
        }

        return Encoding.UTF8.GetString(buf).TrimEnd('\0').Trim();
    }

    private static string GetDeviceString(CL cl, nint device, DeviceInfo info)
    {
        nuint size;
        Check(cl.GetDeviceInfo(device, info, 0, null, &size), "clGetDeviceInfo");
        var buf = new byte[(int)size];
        fixed (byte* p = buf)
        {
            Check(cl.GetDeviceInfo(device, info, size, p, null), "clGetDeviceInfo");
        }

        return Encoding.UTF8.GetString(buf).TrimEnd('\0').Trim();
    }

    private static void Check(int err, string op)
    {
        if (err != 0)
        {
            throw new OpenClException(op, err);
        }
    }
}
