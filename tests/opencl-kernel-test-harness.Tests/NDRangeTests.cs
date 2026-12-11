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

    [Fact]
    public void Equality_IsStructural()
    {
        Assert.Equal(NDRange.Of(4, 8), NDRange.Of(4, 8));
        Assert.Equal(NDRange.Of(4, 8).GetHashCode(), NDRange.Of(4, 8).GetHashCode());
        Assert.True(NDRange.Of(4, 8) == NDRange.Of(4, 8));
        Assert.True(NDRange.Of(8, 4) != NDRange.Of(4, 8));
        Assert.NotEqual(NDRange.Of(8), NDRange.Of(8).WithLocal(4));
    }

    [Fact]
    public void WithLocal_CopiesCallerArray()
    {
        long[] l = [4];
        var r = NDRange.Of(8).WithLocal(l);
        l[0] = 3;
        Assert.Equal(4, r.LocalSize(0));
    }

    [Fact]
    public void Global_CannotBeCastToArray()
    {
        Assert.False(NDRange.Of(4).Global is long[]);
    }

    [Fact]
    public void TotalWorkItems_OverflowIsRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => NDRange.Of(1L << 40, 1L << 40));
    }

    [Fact]
    public void ToString_IsReadable()
    {
        Assert.Equal("64x64 (local 8x8)", NDRange.Of(64, 64).WithLocal(8, 8).ToString());
        Assert.Equal("1024", NDRange.Of(1024).ToString());
    }

    [Fact]
    public void UsableAsDictionaryKey()
    {
        var map = new Dictionary<NDRange, string> { [NDRange.Of(4, 8)] = "a" };
        Assert.Equal("a", map[NDRange.Of(4, 8)]);
    }
}
