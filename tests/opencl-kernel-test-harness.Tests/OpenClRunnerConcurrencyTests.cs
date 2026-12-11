using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

/// <summary>
/// Concurrency and disposal behaviour of a shared <see cref="OpenClRunner"/>. They are skipped when no OpenCL device is installed.
/// </summary>
public class OpenClRunnerConcurrencyTests
{
    [SkippableFact]
    public async Task SharedRunner_EightThreads_ProduceCorrectResults()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        using var runner = OpenClRunner.Create();
        const string src = "kernel void scale(global const float* x, global float* o) { size_t i = get_global_id(0); o[i] = x[i] * K; }";

        var tasks = Enumerable.Range(0, 8).Select(t => Task.Run(() =>
        {
            var reports = new List<IReadOnlyList<MismatchReport>>();
            for (var iteration = 0; iteration < 20; iteration++)
            {
                var scale = t;
                var input = new float[4096];
                for (var j = 0; j < input.Length; j++)
                {
                    input[j] = j * 0.25f + iteration;
                }

                reports.Add(KernelTest.For(src)
                    .Define("K", scale.ToString(System.Globalization.CultureInfo.InvariantCulture))
                    .WithArgs(BufferArg.In(input), BufferArg.Out<float>(4096))
                    .Range(4096)
                    .On(runner)
                    .ShouldMatch((item, args) => args.Buffer<float>(1)[item.X] = args.Buffer<float>(0)[item.X] * scale));
            }

            return reports;
        })).ToArray();

        var results = await Task.WhenAll(tasks);

        foreach (var report in results.SelectMany(r => r).SelectMany(r => r))
        {
            Assert.True(report.IsMatch);
        }
    }

    [SkippableFact]
    public void Run_AfterDispose_ThrowsObjectDisposed()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        var runner = OpenClRunner.Create();
        var spec = new KernelSpec("kernel void k(global float* o) { o[get_global_id(0)] = 1.0f; }", "k", [BufferArg.Out<float>(1)]);

        runner.Dispose();

        Assert.Throws<ObjectDisposedException>(() => runner.Run(spec, NDRange.Of(1)));
    }

    [SkippableFact]
    public void DisposeTwice_IsHarmless()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        var runner = OpenClRunner.Create();

        runner.Dispose();
        var second = Record.Exception(() => runner.Dispose());

        Assert.Null(second);
    }

    [SkippableFact]
    public async Task DisposeWhileRunning_DoesNotCrashProcess()
    {
        Skip.IfNot(OpenClEnvironment.IsAvailable, OpenClEnvironment.UnavailableReason);
        var runner = OpenClRunner.Create();
        const string src = """
            kernel void slow(global float* o) {
                size_t i = get_global_id(0);
                float acc = 0.0f;
                for (int j = 0; j < 2000000; j++) {
                    acc += (float)j * 1e-9f;
                }
                o[i] = acc;
            }
            """;
        var spec = new KernelSpec(src, "slow", [BufferArg.Out<float>(256)]);

        var running = Task.Run(() => runner.Run(spec, NDRange.Of(256)));
        await Task.Delay(100);
        runner.Dispose();

        // Either outcome is acceptable: the run finished before Dispose, or it observed the disposal. A crash would kill the test host.
        var ex = await Record.ExceptionAsync(() => running);
        if (ex is not null)
        {
            Assert.True(ex is ObjectDisposedException or OpenClException, $"Unexpected {ex.GetType().Name}: {ex.Message}");
        }
    }
}
