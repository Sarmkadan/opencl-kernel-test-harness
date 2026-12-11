# opencl-kernel-test-harness

A unit-testing harness for OpenCL C kernels. It runs the same kernel on an OpenCL device and on a plain C# reference implementation, then compares the output buffers element by element with absolute, relative or ULP tolerances.

## Why

Compute kernels fail quietly. A wrong index, a fast-math flag or a driver bug gives you numbers that look fine. The usual fix is a hand-written comparison loop in every project. This library does that part for you:

- One fluent call per kernel test, written with xUnit, NUnit or MSTest.
- ULP-aware comparison, so float rounding noise is accepted and real divergence is not.
- Failure messages list the first N indices that differ, with expected value, actual value, absolute error and ULP distance.
- Compile errors become test failures and point to `file(line,col)` in *your* source, even when the harness added `#define` lines at the top.
- Device tests skip cleanly on machines without OpenCL. On CI, POCL gives you a CPU OpenCL device.

## Install

```bash
dotnet add package OpenClKernelTestHarness
```

You need an OpenCL ICD loader (`libOpenCL.so.1` / `OpenCL.dll`) and at least one driver to run device tests. On Debian/Ubuntu CI: `apt-get install ocl-icd-libopencl1 pocl-opencl-icd`.

## Quick start

```csharp
using OpenClKernelTestHarness;

const string source = """
    __kernel void saxpy(__global const float* x, __global float* y, const float a)
    {
        size_t i = get_global_id(0);
        y[i] = a * x[i] + y[i];
    }
    """;

[SkippableFact]
public void Saxpy_matches_reference()
{
    Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);

    var x = Enumerable.Range(0, 1024).Select(i => i * 0.25f).ToArray();
    var y = new float[1024];

    KernelTest.For(source)
        .WithArgs(BufferArg.In(x, "x"), BufferArg.InOut(y, "y"), ScalarArg.Of(3f))
        .Range(1024)
        .WithTolerance(Tolerance.Ulps(2).OrAbs(1e-7))
        .ShouldMatch((item, args) =>
        {
            var yy = args.Buffer<float>(1);
            yy[item.X] = args.Scalar<float>(2) * args.Buffer<float>(0)[item.X] + yy[item.X];
        });
}
```

On divergence `ShouldMatch` throws `KernelTestFailedException`:

```
Kernel 'saxpy' on OpenCL Gpu 'gfx1100' on 'AMD Accelerated Parallel Processing' diverged from reference (C#) over 1024 work-items:
Buffer 'y': 56 of 1024 elements differ (5.47%) with tolerance abs<=1E-07 or ulps<=2. Max abs error 1, max ULP distance 8388608.
  First 2 divergent indices:
    [200] expected 151, actual 152 (abs 1, ulps 131072)
    [201] expected 151.75, actual 152.75 (abs 1, ulps 131072)
```

### Building blocks

| Type | Role |
|------|------|
| `KernelSpec` | Source, entry point, arguments, `#define`s, build options |
| `BufferArg<T>` / `ScalarArg<T>` | Positional arguments; inputs are never mutated |
| `NDRange` | 1-3D global size with optional work-group size |
| `KernelRunner` | Abstract runner; `OpenClRunner` (Silk.NET.OpenCL) and `ReferenceRunner` (C# delegate per work-item) |
| `BufferComparer` | Element-wise comparison for float, double, half and all integer types |
| `Tolerance` | `Abs`, `Rel`, `Ulps`, combinable with `OrAbs`/`OrRel`/`OrUlps` |
| `MismatchReport` | Counts, max errors, first N divergent indices |
| `BuildLogParser` | Clang and POCL style build logs mapped to user source lines |

Device selection: `OpenClRunner.Create(new OpenClDeviceOptions { Preferred = OpenClDeviceKind.Gpu, AllowFallback = true })`. Set `OCLTH_DISABLE_OPENCL=1` to force device tests to skip.

### Limitations in v0.1

- The reference runner executes work-items one after another (or with `Parallel.For`). It has no barriers and no `__local` memory, so it cannot model kernels that cooperate inside a work-group.
- Vector types (`float4` and so on) must be passed as flat scalar buffers.
- When `NDRange` has no local size, the OpenCL device runner chooses one for the device and kernel, and the reference uses that same size in `ShouldMatch`. Calling `Run` on a runner directly still passes the local size through unchanged.

## Roadmap

- v0.2: `__local` memory and barrier-aware reference execution (work-group phases)
- v0.2: vector element types and struct buffers
- v0.2: run one test on every available device (`OnAllDevices()`)
- v0.2: reusable compiled programs across test cases
- Later: statistical tolerances (mean/max ULP budgets), image arguments, xUnit theory data from NDRange grids

Out of scope: CUDA, Vulkan compute, autotuning, profiling dashboards.

## Build and test

```bash
dotnet build
dotnet test
```

## License

MIT, see [LICENSE](LICENSE).
