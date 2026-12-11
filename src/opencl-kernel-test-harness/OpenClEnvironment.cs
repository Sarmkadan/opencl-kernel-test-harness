namespace OpenClKernelTestHarness;

/// <summary>
/// Probes the machine once for a usable OpenCL device so test suites can skip device cases gracefully.
/// </summary>
public static class OpenClEnvironment
{
    private static readonly Lazy<(bool Available, string Reason, string Description)> Probe =
        new(() => RunProbe(() => Evaluate(name => Environment.GetEnvironmentVariable(name))));

    /// <summary>
    /// Runs <paramref name="attempt"/> and returns its result. Any exception other than <see cref="OutOfMemoryException"/>
    /// is converted into an unavailable result whose reason names the exception type and message, so the probe never throws.
    /// </summary>
    internal static (bool Available, string Reason, string Description) RunProbe(
        Func<(bool Ok, string Reason, string Description)> attempt)
    {
        try
        {
            var (ok, reason, description) = attempt();
            return (ok, reason, description);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return (false, $"OpenCL probe failed: {ex.GetType().Name}: {ex.Message}", string.Empty);
        }
    }

    /// <summary>
    /// Evaluates the probe using <paramref name="readEnvironment"/> for the <c>OCLTH_DISABLE_OPENCL</c> switch.
    /// A value of <c>1</c> disables OpenCL without touching the native runtime.
    /// </summary>
    internal static (bool Available, string Reason, string Description) Evaluate(Func<string, string?> readEnvironment)
    {
        if (string.Equals(readEnvironment("OCLTH_DISABLE_OPENCL"), "1", StringComparison.Ordinal))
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
    }

    /// <summary>Gets a value indicating whether any OpenCL device can be opened.</summary>
    public static bool IsAvailable => Probe.Value.Available;

    /// <summary>Gets the reason OpenCL is unavailable, or an empty string.</summary>
    public static string UnavailableReason => Probe.Value.Reason;

    /// <summary>Gets the description of the device that would be used by default.</summary>
    public static string DefaultDeviceDescription => Probe.Value.Description;
}
