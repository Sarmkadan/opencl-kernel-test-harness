using System.Diagnostics;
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
    private readonly List<GCHandle> _orphanedPins = [];
    private bool _disposed;

    /// <summary><c>CL_COMPLETE</c>: the command has finished executing.</summary>
    private const int ClComplete = 0;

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

    /// <summary>
    /// Gets a value indicating whether a run hit its deadline while the device was still busy. The device context may be
    /// unusable after such a run, so a faulted runner refuses further runs; dispose it and create a new one. Host arrays
    /// of the timed-out run stay pinned for the life of the process, because the device may still write into them.
    /// </summary>
    public bool IsFaulted { get; private set; }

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
            var skipped = new List<string>();
            var candidates = EnumerateDevices(cl, options.PlatformNameContains, skipped);
            if (candidates.Count == 0)
            {
                reason = "No OpenCL devices found" + (options.PlatformNameContains is null ? "." : $" on platforms matching '{options.PlatformNameContains}'.") + SkippedSuffix(skipped);
                return false;
            }

            var pick = candidates.FirstOrDefault(c => options.Preferred == OpenClDeviceKind.Any || c.Kind == options.Preferred);
            if (pick.Device == 0 && options.AllowFallback)
            {
                pick = candidates[0];
            }

            if (pick.Device == 0)
            {
                reason = $"No OpenCL {options.Preferred} device found (available: {string.Join(", ", candidates.Select(c => $"{c.Kind} '{c.Name}'"))}).{SkippedSuffix(skipped)}";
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
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range) => RunCore(spec, range, CancellationToken.None);

    /// <summary>
    /// Enqueues the kernel and the output reads without blocking, then polls their event status until they complete.
    /// The token is polled while the device is busy; if it is cancelled first, <see cref="IsFaulted"/> becomes
    /// <see langword="true"/> and a <see cref="KernelTestFailedException"/> is thrown.
    /// </summary>
    /// <exception cref="KernelTestFailedException">The deadline passed before the kernel finished; the runner is now faulted.</exception>
    /// <exception cref="InvalidOperationException">The runner is faulted from an earlier timed-out run.</exception>
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (IsFaulted)
        {
            throw new InvalidOperationException($"{Description} is faulted after a timed-out run and cannot run more kernels; create a new runner.");
        }

        var started = Stopwatch.GetTimestamp();
        var values = CreateWorkingValues(spec);
        var program = BuildProgram(spec);
        nint kernel = 0;
        var buffers = new nint[spec.Args.Count];
        var hostPointers = new nint[spec.Args.Count];
        var pins = new List<GCHandle>();
        var events = new List<nint>();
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
                    hostPointers[i] = handle.AddrOfPinnedObject();
                    var bytes = (nuint)System.Buffer.ByteLength(array);
                    var flags = MemFlags.CopyHostPtr | (arg.IsComparedOutput ? MemFlags.ReadWrite : MemFlags.ReadOnly);
                    buffers[i] = _cl.CreateBuffer(_context, flags, bytes, (void*)hostPointers[i], &err);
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

            nint kernelEvent;
            Check(_cl.EnqueueNdrangeKernel(_queue, kernel, (uint)dims, null, global, range.Local is null ? null : local, 0, null, &kernelEvent), "clEnqueueNDRangeKernel");
            events.Add(kernelEvent);

            for (var i = 0; i < spec.Args.Count; i++)
            {
                if (spec.Args[i].IsComparedOutput)
                {
                    nint readEvent;
                    var bytes = (nuint)System.Buffer.ByteLength((Array)values[i]);
                    Check(_cl.EnqueueReadBuffer(_queue, buffers[i], false, 0, bytes, (void*)hostPointers[i], 1, &kernelEvent, &readEvent), "clEnqueueReadBuffer");
                    events.Add(readEvent);
                }
            }

            if (!WaitForEvents(events, cancellationToken))
            {
                // The device may still write into the pinned arrays, so they must stay pinned for the rest of the process.
                _orphanedPins.AddRange(pins);
                pins.Clear();
                IsFaulted = true;
                throw new KernelTestFailedException(
                    FormattableString.Invariant($"{Description} did not finish kernel '{spec.EntryPoint}' before the deadline; gave up after {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms. The runner is faulted and must not be reused."),
                    []);
            }

            return CollectResult(spec, values);
        }
        finally
        {
            foreach (var e in events)
            {
                _cl.ReleaseEvent(e);
            }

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

    /// <summary>
    /// Polls <c>CL_EVENT_COMMAND_EXECUTION_STATUS</c> of every event until all report <c>CL_COMPLETE</c>.
    /// </summary>
    /// <returns><see langword="true"/> when all events completed; <see langword="false"/> when the token was cancelled first.</returns>
    /// <exception cref="OpenClException">An event reported a negative execution status (an OpenCL error).</exception>
    private bool WaitForEvents(IReadOnlyList<nint> events, CancellationToken cancellationToken)
    {
        while (true)
        {
            var pending = 0;
            foreach (var e in events)
            {
                int status;
                Check(_cl.GetEventInfo(e, EventInfo.CommandExecutionStatus, (nuint)sizeof(int), &status, null), "clGetEventInfo");
                if (status < 0)
                {
                    throw new OpenClException("command execution", status);
                }

                if (status != ClComplete)
                {
                    pending++;
                }
            }

            if (pending == 0)
            {
                return true;
            }

            if (cancellationToken.IsCancellationRequested)
            {
                return false;
            }

            Thread.Sleep(1);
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

    private static List<(nint Device, string Platform, string Name, OpenClDeviceKind Kind)> EnumerateDevices(CL cl, string? platformFilter, List<string> skipped)
    {
        uint numPlatforms;
        var err = cl.GetPlatformIDs(0, null, &numPlatforms);
        if (err != 0 || numPlatforms == 0)
        {
            return new();
        }

        var platforms = new nint[numPlatforms];
        fixed (nint* pp = platforms)
        {
            Check(cl.GetPlatformIDs(numPlatforms, pp, null), "clGetPlatformIDs");
        }

        return CollectDevices(
            platforms,
            platform => GetPlatformString(cl, platform, PlatformInfo.Name),
            platform => QueryDeviceIds(cl, platform),
            device => DescribeDevice(cl, device),
            platformFilter,
            skipped);
    }

    /// <summary>
    /// Collects usable devices from the given platforms. A platform or device whose queries throw
    /// <see cref="OpenClException"/> is recorded in <paramref name="skipped"/> and the walk continues;
    /// devices reporting themselves unavailable are skipped the same way.
    /// </summary>
    internal static List<(nint Device, string Platform, string Name, OpenClDeviceKind Kind)> CollectDevices(
        IReadOnlyList<nint> platforms,
        Func<nint, string> platformName,
        Func<nint, IReadOnlyList<nint>> devicesOf,
        Func<nint, (string Name, OpenClDeviceKind Kind, bool Available)> describe,
        string? platformFilter,
        List<string> skipped)
    {
        var result = new List<(nint Device, string Platform, string Name, OpenClDeviceKind Kind)>();
        for (var p = 0; p < platforms.Count; p++)
        {
            string pname;
            IReadOnlyList<nint> devices;
            try
            {
                pname = platformName(platforms[p]);
                if (platformFilter is not null && !pname.Contains(platformFilter, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                devices = devicesOf(platforms[p]);
            }
            catch (OpenClException ex)
            {
                skipped.Add($"platform #{p + 1}: {ex.Message}");
                continue;
            }

            for (var d = 0; d < devices.Count; d++)
            {
                try
                {
                    var (name, kind, available) = describe(devices[d]);
                    if (!available)
                    {
                        skipped.Add($"device '{name}' on '{pname}': not available");
                        continue;
                    }

                    result.Add((devices[d], pname, name, kind));
                }
                catch (OpenClException ex)
                {
                    skipped.Add($"device #{d + 1} on '{pname}': {ex.Message}");
                }
            }
        }

        return result;
    }

    private static string SkippedSuffix(List<string> skipped)
        => skipped.Count == 0 ? string.Empty : $" Skipped: {string.Join("; ", skipped)}.";

    private static nint[] QueryDeviceIds(CL cl, nint platform)
    {
        uint numDevices;
        if (cl.GetDeviceIDs(platform, DeviceType.All, 0, null, &numDevices) != 0 || numDevices == 0)
        {
            return [];
        }

        var devices = new nint[numDevices];
        fixed (nint* pd = devices)
        {
            Check(cl.GetDeviceIDs(platform, DeviceType.All, numDevices, pd, null), "clGetDeviceIDs");
        }

        return devices;
    }

    private static (string Name, OpenClDeviceKind Kind, bool Available) DescribeDevice(CL cl, nint device)
    {
        DeviceType type;
        Check(cl.GetDeviceInfo(device, DeviceInfo.Type, (nuint)sizeof(DeviceType), &type, null), "clGetDeviceInfo");
        var kind = type.HasFlag(DeviceType.Gpu) ? OpenClDeviceKind.Gpu
            : type.HasFlag(DeviceType.Cpu) ? OpenClDeviceKind.Cpu
            : type.HasFlag(DeviceType.Accelerator) ? OpenClDeviceKind.Accelerator
            : OpenClDeviceKind.Any;

        uint available;
        Check(cl.GetDeviceInfo(device, DeviceInfo.Available, (nuint)sizeof(uint), &available, null), "clGetDeviceInfo");
        return (GetDeviceString(cl, device, DeviceInfo.Name), kind, available != 0);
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
