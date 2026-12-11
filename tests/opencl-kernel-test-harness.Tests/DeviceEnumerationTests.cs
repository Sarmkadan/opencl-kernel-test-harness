using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

/// <summary>Device collection logic, exercised with fake native delegates (no OpenCL runtime needed).</summary>
public class DeviceEnumerationTests
{
    private static readonly nint Platform1 = 1;
    private static readonly nint Platform2 = 2;

    private static (string Name, OpenClDeviceKind Kind, bool Available) Cpu(string name) => (name, OpenClDeviceKind.Cpu, true);

    [Fact]
    public void BrokenPlatform_DoesNotHideHealthyOnes()
    {
        var skipped = new List<string>();
        var result = OpenClRunner.CollectDevices(
            new[] { Platform1, Platform2 },
            p => p == Platform1 ? throw new OpenClException("clGetPlatformInfo", -1001) : "Portable Computing Language",
            p => p == Platform2 ? new[] { (nint)20 } : Array.Empty<nint>(),
            d => Cpu("pocl-cpu"),
            platformFilter: null,
            skipped);

        var device = Assert.Single(result);
        Assert.Equal((nint)20, device.Device);
        Assert.Equal("pocl-cpu", device.Name);
        var entry = Assert.Single(skipped);
        Assert.Contains("clGetPlatformInfo", entry);
    }

    [Fact]
    public void UnavailableDevice_IsSkipped()
    {
        var skipped = new List<string>();
        var result = OpenClRunner.CollectDevices(
            new[] { Platform1 },
            _ => "NVIDIA CUDA",
            _ => new[] { (nint)10, (nint)11 },
            d => d == 10 ? ("GeForce Off", OpenClDeviceKind.Gpu, false) : ("GeForce On", OpenClDeviceKind.Gpu, true),
            platformFilter: null,
            skipped);

        var device = Assert.Single(result);
        Assert.Equal((nint)11, device.Device);
        var entry = Assert.Single(skipped);
        Assert.Contains("GeForce Off", entry);
        Assert.Contains("not available", entry);
    }

    [Fact]
    public void BrokenDevice_IsSkipped_OthersKept()
    {
        var skipped = new List<string>();
        var result = OpenClRunner.CollectDevices(
            new[] { Platform1 },
            _ => "Portable Computing Language",
            _ => new[] { (nint)10, (nint)11, (nint)12 },
            d => d == 11 ? throw new OpenClException("clGetDeviceInfo", -30) : Cpu($"cpu-{d}"),
            platformFilter: null,
            skipped);

        Assert.Equal(new nint[] { 10, 12 }, result.Select(r => r.Device).ToArray());
        var entry = Assert.Single(skipped);
        Assert.Contains("clGetDeviceInfo", entry);
    }

    [Fact]
    public void PlatformFilter_IsCaseInsensitive()
    {
        var skipped = new List<string>();
        var result = OpenClRunner.CollectDevices(
            new[] { Platform1, Platform2 },
            p => p == Platform1 ? "NVIDIA CUDA" : "Portable Computing Language",
            p => new[] { p + 100 },
            d => Cpu("dev"),
            platformFilter: "portable",
            skipped);

        var device = Assert.Single(result);
        Assert.Equal("Portable Computing Language", device.Platform);
        Assert.Empty(skipped);
    }

    [Fact]
    public void NoPlatforms_ReturnsEmpty()
    {
        var skipped = new List<string>();
        var result = OpenClRunner.CollectDevices(
            Array.Empty<nint>(),
            _ => throw new InvalidOperationException("must not be called"),
            _ => throw new InvalidOperationException("must not be called"),
            _ => throw new InvalidOperationException("must not be called"),
            platformFilter: null,
            skipped);

        Assert.Empty(result);
        Assert.Empty(skipped);
    }
}
