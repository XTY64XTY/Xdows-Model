using System.Runtime.InteropServices;

namespace Xdows_Model_Maker;

/// <summary>采样系统 CPU 占用率与内存占用（Windows P/Invoke，非 Windows 或失败时返回 null）。</summary>
internal sealed class SystemUsageMonitor
{
    private readonly object _gate = new();
    private ulong _lastIdle;
    private ulong _lastKernel;
    private ulong _lastUser;
    private bool _hasBaseline;
    private DateTime _lastSampleUtc = DateTime.MinValue;
    private double? _cpuPercent;
    private ulong _memoryUsedBytes;
    private ulong _memoryTotalBytes;
    private bool _memoryValid;

    public (double? CpuPercent, ulong MemoryUsedBytes, ulong MemoryTotalBytes) Sample()
    {
        if (!OperatingSystem.IsWindows())
            return (null, 0, 0);

        lock (_gate)
        {
            DateTime now = DateTime.UtcNow;
            if (now - _lastSampleUtc >= TimeSpan.FromMilliseconds(750))
            {
                SampleCpu(now);
                SampleMemory();
                _lastSampleUtc = now;
            }
            return (_cpuPercent, _memoryUsedBytes, _memoryTotalBytes);
        }
    }

    private void SampleCpu(DateTime now)
    {
        if (!GetSystemTimes(out FileTime idle, out FileTime kernel, out FileTime user))
            return;
        ulong idleTicks = ToUInt64(idle);
        ulong kernelTicks = ToUInt64(kernel);
        ulong userTicks = ToUInt64(user);

        if (_hasBaseline)
        {
            ulong idleDelta = idleTicks - _lastIdle;
            ulong kernelDelta = kernelTicks - _lastKernel;
            ulong userDelta = userTicks - _lastUser;
            ulong total = kernelDelta + userDelta;
            if (total > 0)
            {
                double busy = total > idleDelta ? (double)(total - idleDelta) / total : 0;
                _cpuPercent = Math.Clamp(busy * 100.0, 0.0, 100.0);
            }
        }
        _lastIdle = idleTicks;
        _lastKernel = kernelTicks;
        _lastUser = userTicks;
        _hasBaseline = true;
        _ = now;
    }

    private void SampleMemory()
    {
        var status = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        if (!GlobalMemoryStatusEx(ref status))
            return;
        _memoryUsedBytes = status.TotalPhys - status.AvailPhys;
        _memoryTotalBytes = status.TotalPhys;
        _memoryValid = true;
    }

    public bool HasMemory => _memoryValid;

    private static ulong ToUInt64(FileTime time) => ((ulong)time.High << 32) | time.Low;

    [StructLayout(LayoutKind.Sequential)]
    private struct FileTime
    {
        public uint Low;
        public uint High;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemTimes(out FileTime idleTime, out FileTime kernelTime, out FileTime userTime);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);
}
