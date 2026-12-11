using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class KernelNameHintTests
{
    private static readonly string[] Available = ["saxpy", "scale"];

    [Fact]
    public void CaseMismatch_SuggestsExactCase()
    {
        var text = KernelNameHint.Describe("Saxpy", Available);

        Assert.Equal("Kernel 'Saxpy' not found. Available kernels: saxpy, scale. Did you mean 'saxpy'? (names are case-sensitive)", text);
    }

    [Fact]
    public void Typo_SuggestsClosest()
    {
        var text = KernelNameHint.Describe("saxp", Available);

        Assert.Contains("Did you mean 'saxpy'?", text);
    }

    [Fact]
    public void FarName_NoSuggestion()
    {
        var text = KernelNameHint.Describe("transpose", Available);

        Assert.DoesNotContain("Did you mean", text);
        Assert.Contains("Available kernels: saxpy, scale.", text);
    }

    [Fact]
    public void EmptyList_MentionsIfdef()
    {
        var text = KernelNameHint.Describe("saxpy", []);

        Assert.Contains("The program defines no kernels (check #ifdef guards and Define(...) values).", text);
        Assert.DoesNotContain("Did you mean", text);
    }

    [Fact]
    public void NameWithTrailingSpace_Suggests()
    {
        var text = KernelNameHint.Describe("saxpy ", Available);

        Assert.Contains("Did you mean 'saxpy'?", text);
    }

    [Fact]
    public void TiedDistances_PickFirstInList()
    {
        var text = KernelNameHint.Describe("ab", ["ax", "xb"]);

        Assert.Contains("Did you mean 'ax'?", text);
    }
}
