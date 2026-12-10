using OpenClKernelTestHarness;

namespace OpenClKernelTestHarness.Tests;

public class OpenClErrorNamesTests
{
    [Theory]
    [InlineData(0, "CL_SUCCESS")]
    [InlineData(-5, "CL_OUT_OF_RESOURCES")]
    [InlineData(-11, "CL_BUILD_PROGRAM_FAILURE")]
    [InlineData(-30, "CL_INVALID_VALUE")]
    [InlineData(-54, "CL_INVALID_WORK_GROUP_SIZE")]
    [InlineData(-69, "CL_INVALID_PIPE_SIZE")]
    [InlineData(-72, "CL_MAX_SIZE_RESTRICTION_EXCEEDED")]
    public void KnownCode_MapsToSymbolicName(int code, string name)
    {
        Assert.Equal(name, OpenClErrorNames.TryGetName(code));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-20)]
    [InlineData(-999)]
    public void UnknownCode_HasNoName(int code)
    {
        Assert.Null(OpenClErrorNames.TryGetName(code));
        Assert.Equal($"OpenCL error {code}", OpenClErrorNames.Describe(code));
    }

    [Fact]
    public void Describe_IncludesNameAndNumericCode()
    {
        Assert.Equal("CL_INVALID_WORK_GROUP_SIZE (-54)", OpenClErrorNames.Describe(-54));
    }

    [Fact]
    public void OpenClException_MessageUsesSymbolicName()
    {
        var ex = new OpenClException("clEnqueueNDRangeKernel", -54);
        Assert.Equal("clEnqueueNDRangeKernel failed with CL_INVALID_WORK_GROUP_SIZE (-54).", ex.Message);
        Assert.Equal(-54, ex.ErrorCode);
    }

    [Fact]
    public void OpenClException_UnknownCodeFallsBackToNumber()
    {
        var ex = new OpenClException("clFinish", -999);
        Assert.Equal("clFinish failed with OpenCL error -999.", ex.Message);
    }
}
