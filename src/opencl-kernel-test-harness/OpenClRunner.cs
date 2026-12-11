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
/// Runs kernels on a real OpenCL device through Silk.NET.OpenCL. A runner may be shared between threads; calls are serialized.
/// </summary>
public sealed unsafe class OpenClRunner : KernelRunner
{
    private readonly CL _cl;
    private readonly nint _device;
    private readonly nint _context;
    private readonly nint _queue;
    private readonly List<GCHandle> _orphanedPins = [];
    private readonly object _gate = new();
    private volatile bool _disposed;

    /// <summary><c>CL_COMPLETE</c>: the command has finished executing.</summary>
    private const int ClComplete = 0;

    /// <summary><c>CL_INVALID_MEM_OBJECT</c>: a buffer handle was passed for an argument that is not a buffer.</summary>
    private const int ClInvalidMemObject = -38;

    /// <summary><c>CL_INVALID_ARG_VALUE</c>: the argument value is not valid for the kernel parameter.</summary>
    private const int ClInvalidArgValue = -50;

    /// <summary><c>CL_INVALID_ARG_SIZE</c>: the argument size does not match the kernel parameter size.</summary>
    private const int ClInvalidArgSize = -51;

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
        catch (Exception ex) when (ex is BadImageFormatException or TypeInitializationException)
        {
            reason = $"OpenCL runtime not usable: {ex.Message}";
            return false;
        }

        var created = false;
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
            created = true;
            reason = string.Empty;
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or OpenClException)
        {
            reason = $"OpenCL initialisation failed: {ex.Message}";
            return false;
        }
        finally
        {
            // The runner owns the native library handle only once it exists; every other exit releases it here.
            if (!created)
            {
                cl.Dispose();
            }
        }
    }

    /// <inheritdoc />
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range) => RunCore(spec, range, CancellationToken.None);

    /// <summary>
    /// Replaces an implicit work-group size with one this device and kernel accept, chosen by <see cref="SelectLocalSize"/>.
    /// A range that already has a local size is returned unchanged.
    /// </summary>
    /// <exception cref="KernelBuildException">The program does not build for this device.</exception>
    internal override NDRange ResolveRange(KernelSpec spec, NDRange range)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (range.Local is not null)
            {
                return range;
            }

            var program = BuildProgram(spec);
            nint kernel = 0;
            try
            {
                int err;
                kernel = _cl.CreateKernel(program, spec.EntryPoint, &err);
                if (err != 0)
                {
                    throw KernelNotFound(spec, program, err);
                }

                nuint kernelMax;
                Check(_cl.GetKernelWorkGroupInfo(kernel, _device, KernelWorkGroupInfo.WorkGroupSize, (nuint)sizeof(nuint), &kernelMax, null), "clGetKernelWorkGroupInfo");
                var local = SelectLocalSize(range.Global, QueryMaxWorkItemSizes(), (long)kernelMax);
                return range.WithLocal(local);
            }
            finally
            {
                if (kernel != 0)
                {
                    _cl.ReleaseKernel(kernel);
                }

                _cl.ReleaseProgram(program);
            }
        }
    }

    private long[] QueryMaxWorkItemSizes()
    {
        nuint size;
        Check(_cl.GetDeviceInfo(_device, DeviceInfo.MaxWorkItemSizes, 0, null, &size), "clGetDeviceInfo");
        var sizes = new nuint[(int)size / sizeof(nuint)];
        fixed (nuint* p = sizes)
        {
            Check(_cl.GetDeviceInfo(_device, DeviceInfo.MaxWorkItemSizes, size, p, null), "clGetDeviceInfo");
        }

        return sizes.Select(s => (long)s).ToArray();
    }

    /// <summary>
    /// Chooses a work-group size for <paramref name="global"/>: per dimension the largest divisor of the global size that
    /// does not exceed that dimension's device limit, with the product of all dimensions kept within <paramref name="maxTotal"/>.
    /// A dimension without a device limit entry is limited to 1.
    /// </summary>
    internal static long[] SelectLocalSize(IReadOnlyList<long> global, IReadOnlyList<long> maxPerDimension, long maxTotal)
    {
        var local = new long[global.Count];
        var budget = maxTotal;
        for (var d = 0; d < global.Count; d++)
        {
            var perDimension = d < maxPerDimension.Count ? maxPerDimension[d] : 1;
            local[d] = LargestDivisorAtMost(global[d], Math.Min(perDimension, budget));
            budget /= local[d];
        }

        return local;
    }

    /// <summary>Returns the largest divisor of <paramref name="n"/> that is at most <paramref name="limit"/>, or 1 when none exists.</summary>
    internal static long LargestDivisorAtMost(long n, long limit)
    {
        for (var d = Math.Min(n, limit); d > 1; d--)
        {
            if (n % d == 0)
            {
                return d;
            }
        }

        return 1;
    }

    /// <summary>
    /// Enqueues the kernel and the output reads without blocking, then polls their event status until they complete.
    /// The token is polled while the device is busy; if it is cancelled first, <see cref="IsFaulted"/> becomes
    /// <see langword="true"/> and a <see cref="KernelTestFailedException"/> is thrown.
    /// </summary>
    /// <exception cref="KernelTestFailedException">The deadline passed before the kernel finished; the runner is now faulted.</exception>
    /// <exception cref="InvalidOperationException">The runner is faulted from an earlier timed-out run.</exception>
    protected override KernelRunResult RunCore(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            return RunOnDevice(spec, range, cancellationToken);
        }
    }

    private KernelRunResult RunOnDevice(KernelSpec spec, NDRange range, CancellationToken cancellationToken)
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
                throw KernelNotFound(spec, program, err);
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

            BindArguments(kernel, spec, values, buffers, hostPointers, pins);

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
        // Waits for a run in progress on another thread, so the native library is not unloaded under it.
        lock (_gate)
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

    /// <summary>
    /// Builds the error for an entry point that <c>clCreateKernel</c> could not find. The message lists the kernels the
    /// compiled program contains; when the runtime does not report them, it falls back to scanning the source and says so.
    /// </summary>
    private KernelBuildException KernelNotFound(KernelSpec spec, nint program, int err)
    {
        var names = GetProgramKernelNames(program);
        var note = string.Empty;
        if (names.Length == 0)
        {
            names = [.. KernelSpec.DetectEntryPoints(spec.Source)];
            note = " The runtime reported no kernel names, so the list was read from the source text and may include kernels the compiler disabled.";
        }

        // One error line: the build-log parser keeps only error lines once it finds any, so the hint must be on one.
        var log = $"error: kernel '{spec.EntryPoint}' not found in program (clCreateKernel error {err}). {KernelNameHint.Describe(spec.EntryPoint, names)}{note}";
        return new KernelBuildException(spec, log, err);
    }

    /// <summary>Returns the kernel names of a built program (<c>CL_PROGRAM_KERNEL_NAMES</c>), or an empty array when they cannot be read.</summary>
    private string[] GetProgramKernelNames(nint program)
    {
        nuint size;
        if (_cl.GetProgramInfo(program, ProgramInfo.KernelNames, 0, null, &size) != 0 || size == 0)
        {
            return [];
        }

        var buf = new byte[(int)size];
        fixed (byte* p = buf)
        {
            if (_cl.GetProgramInfo(program, ProgramInfo.KernelNames, size, p, null) != 0)
            {
                return [];
            }
        }

        return Encoding.UTF8.GetString(buf).TrimEnd('\0').Split(';', StringSplitOptions.RemoveEmptyEntries);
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

    /// <summary>
    /// Creates a buffer for every array argument and binds all arguments to <paramref name="kernel"/>.
    /// A size or value mismatch (<c>CL_INVALID_ARG_SIZE</c>, <c>CL_INVALID_ARG_VALUE</c>, <c>CL_INVALID_MEM_OBJECT</c>)
    /// throws an <see cref="ArgumentException"/> that names the argument and the kernel parameter when the driver reports them.
    /// </summary>
    /// <exception cref="ArgumentException">The host argument does not match the kernel parameter.</exception>
    /// <exception cref="OpenClException">Any other OpenCL error.</exception>
    private void BindArguments(nint kernel, KernelSpec spec, object[] values, nint[] buffers, nint[] hostPointers, List<GCHandle> pins)
    {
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
                int err;
                buffers[i] = _cl.CreateBuffer(_context, flags, bytes, (void*)hostPointers[i], &err);
                Check(err, "clCreateBuffer");
                var mem = buffers[i];
                var setErr = _cl.SetKernelArg(kernel, (uint)i, (nuint)sizeof(nint), &mem);
                ThrowIfArgumentMismatch(kernel, i, arg, sizeof(nint), isBuffer: true, setErr);
                Check(setErr, $"clSetKernelArg({i})");
            }
            else
            {
                var bytes = ScalarBytes(arg);
                fixed (byte* p = bytes)
                {
                    var setErr = _cl.SetKernelArg(kernel, (uint)i, (nuint)bytes.Length, p);
                    ThrowIfArgumentMismatch(kernel, i, arg, bytes.Length, isBuffer: false, setErr);
                    Check(setErr, $"clSetKernelArg({i})");
                }
            }
        }
    }

    /// <summary>
    /// Throws an <see cref="ArgumentException"/> describing the mismatch when <paramref name="errorCode"/> is one of the
    /// argument-type errors; returns normally for every other code, which the caller passes to <see cref="Check"/>.
    /// </summary>
    private void ThrowIfArgumentMismatch(nint kernel, int index, KernelArg arg, int hostBytes, bool isBuffer, int errorCode)
    {
        if (errorCode is not (ClInvalidArgSize or ClInvalidArgValue or ClInvalidMemObject))
        {
            return;
        }

        // Best effort: the parameter type and name are only available when the driver keeps them or the program was built with -cl-kernel-arg-info.
        var typeName = QueryKernelArgString(kernel, index, KernelArgInfo.TypeName);
        var paramName = QueryKernelArgString(kernel, index, KernelArgInfo.Name);
        throw new ArgumentException(DescribeArgMismatch(index, arg, hostBytes, isBuffer, typeName, paramName, errorCode));
    }

    /// <summary>
    /// Returns the kernel argument information string, or <see langword="null"/> when the driver does not provide it.
    /// </summary>
    private string? QueryKernelArgString(nint kernel, int index, KernelArgInfo info)
    {
        nuint size;
        if (_cl.GetKernelArgInfo(kernel, (uint)index, info, 0, null, &size) != 0 || size == 0)
        {
            return null;
        }

        var buf = new byte[(int)size];
        fixed (byte* p = buf)
        {
            if (_cl.GetKernelArgInfo(kernel, (uint)index, info, size, p, null) != 0)
            {
                return null;
            }
        }

        var text = Encoding.UTF8.GetString(buf).TrimEnd('\0').Trim();
        return text.Length == 0 ? null : text;
    }

    /// <summary>
    /// Builds the diagnostic for an argument whose host type does not match the kernel parameter.
    /// </summary>
    /// <param name="index">Zero-based argument position.</param>
    /// <param name="arg">The supplied argument.</param>
    /// <param name="hostBytes">Size in bytes of the host scalar passed to <c>clSetKernelArg</c>.</param>
    /// <param name="isBuffer">Whether a buffer handle, rather than a scalar, was passed.</param>
    /// <param name="kernelTypeName">The kernel parameter type (for example <c>float</c>), or <see langword="null"/> when unknown.</param>
    /// <param name="kernelParamName">The kernel parameter name, or <see langword="null"/> when unknown.</param>
    /// <param name="errorCode">The OpenCL error returned by <c>clSetKernelArg</c>.</param>
    internal static string DescribeArgMismatch(int index, KernelArg arg, int hostBytes, bool isBuffer, string? kernelTypeName, string? kernelParamName, int errorCode)
    {
        var declared = string.Join(' ', new[] { kernelTypeName, kernelParamName }.Where(s => !string.IsNullOrEmpty(s)));
        var parameter = declared.Length == 0 ? "the kernel parameter" : $"kernel parameter '{declared}'";
        var head = $"Argument {index} ('{arg.DisplayName(index)}'):";
        var code = $"clSetKernelArg returned {errorCode}";
        return isBuffer
            ? $"{head} a buffer of {arg.ElementType.Name} was supplied, but {parameter} is not a buffer ({code})."
            : $"{head} host scalar of {arg.ElementType.Name} ({hostBytes} bytes) does not match {parameter} ({code}). Use ScalarArg.Of with the matching C# type.";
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
