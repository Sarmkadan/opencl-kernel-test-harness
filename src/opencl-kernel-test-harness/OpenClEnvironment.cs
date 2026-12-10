namespace OpenClKernelTestHarness;

/// <summary>
/// Probes the machine once for a usable OpenCL device so test suites can skip device cases gracefully.
/// </summary>
public static class OpenClEnvironment
{
    private static readonly Lazy<(bool Available, string Reason, string Description)> Probe = new(() =>
    {
        if (string.Equals(Environment.GetEnvironmentVariable("OCLTH_DISABLE_OPENCL"), "1", StringComparison.Ordinal))
        {
            return (false, "OpenCL disabled by OCLTH_DISABLE_OPENCL=1.", string.Empty);
        }

        if (!OpenClRunner.TryCreate(out var runner, out var reason))
        {
            return (false, reason, string.Empty);
        }

        using (runner)
        {
            return (true, string.Empty, runner.Description);
        }
    });

    /// <summary>Gets a value indicating whether any OpenCL device can be opened.</summary>
    public static bool IsAvailable => Probe.Value.Available;

    /// <summary>Gets the reason OpenCL is unavailable, or an empty string.</summary>
    public static string UnavailableReason => Probe.Value.Reason;

    /// <summary>Gets the description of the device that would be used by default.</summary>
    public static string DefaultDeviceDescription => Probe.Value.Description;
}
