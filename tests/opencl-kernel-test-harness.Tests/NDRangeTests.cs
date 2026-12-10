using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class NDRangeTests
{
    [Fact]
    public void TotalWorkItems_IsProductOfDimensions()
    {
        Assert.Equal(24, NDRange.Of(2, 3, 4).TotalWorkItems);
        Assert.Equal(3, NDRange.Of(2, 3, 4).Dimensions);
    }

    [Fact]
    public void InvalidSizes_AreRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => NDRange.Of(0));
        Assert.Throws<ArgumentException>(() => NDRange.Of(100).WithLocal(30));
        Assert.Throws<ArgumentException>(() => NDRange.Of(64, 64).WithLocal(8));
    }

    [Fact]
    public void LocalSize_DefaultsToOne()
    {
        Assert.Equal(1, NDRange.Of(64).LocalSize(0));
        Assert.Equal(16, NDRange.Of(64).WithLocal(16).LocalSize(0));
    }
}
