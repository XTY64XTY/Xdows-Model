using System.Runtime.InteropServices;

namespace Xdows_Model_Maker;

/// <summary>只在菜单显示期间接管 Windows 控制台的鼠标输入。</summary>
internal sealed class ConsoleMenuInput : IDisposable
{
    private const uint EnableWindowInput = 0x08, EnableMouseInput = 0x10, QuickEdit = 0x40,
        ExtendedFlags = 0x80, VirtualTerminalInput = 0x200;
    private const ushort KeyEvent = 1, MouseEvent = 2;
    private const uint MouseMoved = 1, MouseWheeled = 4, LeftButton = 1;
    private const uint Timeout = 258;
    private const uint VirtualTerminalOutput = 0x04;
    private readonly nint _handle;
    private readonly uint _previousMode;
    private readonly bool _trackMouse;
    private bool _enabled;

    internal readonly record struct Input(ConsoleKey Key, int Column = -1, int Row = -1, bool Click = false);

    public ConsoleMenuInput()
    {
        if (!OperatingSystem.IsWindows() || Console.IsInputRedirected || Console.IsOutputRedirected)
            return;
        _handle = GetStdHandle(-10); // STD_INPUT_HANDLE
        if (!GetConsoleMode(_handle, out _previousMode))
            return;
        uint mode = (_previousMode | ExtendedFlags | EnableMouseInput | EnableWindowInput) & ~(QuickEdit | VirtualTerminalInput);
        _enabled = SetConsoleMode(_handle, mode);
        if (!_enabled)
            return;

        // ConPTY 前端需要显式请求鼠标移动与 SGR 坐标，经典控制台直接使用 MOUSE_EVENT。
        _trackMouse = GetConsoleMode(GetStdHandle(-11), out uint output) && (output & VirtualTerminalOutput) != 0;
        Console.CancelKeyPress += RestoreOnCancel;
        if (_trackMouse)
            Console.Write("\x1b[?1006h\x1b[?1003h");
    }

    public Input? Read()
    {
        if (!_enabled)
        {
            if (Console.IsOutputRedirected || Console.KeyAvailable)
                return new Input(Console.ReadKey(intercept: true).Key);
            Thread.Sleep(50);
            return null;
        }

        // 有输入立即唤醒；没有窗口事件的宿主也会定期重新检查可见区域大小。
        uint wait = WaitForSingleObject(_handle, 50);
        if (wait == Timeout)
            return null;
        if (wait != 0 || !ReadConsoleInputW(_handle, out InputRecord record, 1, out uint read) || read == 0)
        {
            Dispose();
            return null;
        }
        if (record.Type == KeyEvent && record.KeyDown != 0 && record.VirtualKey != 0)
            return new Input((ConsoleKey)record.VirtualKey);
        if (record.Type != MouseEvent)
            return null;
        if (record.Flags == MouseWheeled)
            return new Input((short)(record.Buttons >> 16) > 0 ? ConsoleKey.UpArrow : ConsoleKey.DownArrow);

        bool click = record.Flags == 0 && record.Buttons == LeftButton;
        if (!click && (record.Flags != MouseMoved || record.Buttons != 0))
            return null;
        return new Input(0, record.X - Console.WindowLeft, record.Y - Console.WindowTop, click);
    }

    private void RestoreOnCancel(object? sender, ConsoleCancelEventArgs args) => Dispose();

    public void Dispose()
    {
        if (!_enabled)
            return;
        _enabled = false;
        Console.CancelKeyPress -= RestoreOnCancel;
        SetConsoleMode(_handle, _previousMode);
        if (_trackMouse)
            Console.Write("\x1b[?1003l\x1b[?1006l");
    }

    // INPUT_RECORD 的联合体从第 4 字节开始，键盘和鼠标共享同一段内存。
    [StructLayout(LayoutKind.Explicit, Size = 20)]
    private struct InputRecord
    {
        [FieldOffset(0)] public ushort Type;
        [FieldOffset(4)] public int KeyDown;
        [FieldOffset(10)] public ushort VirtualKey;
        [FieldOffset(4)] public short X;
        [FieldOffset(6)] public short Y;
        [FieldOffset(8)] public uint Buttons;
        [FieldOffset(16)] public uint Flags;
    }

    [DllImport("kernel32.dll")]
    private static extern nint GetStdHandle(int id);

    [DllImport("kernel32.dll")]
    private static extern bool GetConsoleMode(nint handle, out uint mode);

    [DllImport("kernel32.dll")]
    private static extern bool SetConsoleMode(nint handle, uint mode);

    [DllImport("kernel32.dll")]
    private static extern uint WaitForSingleObject(nint handle, uint milliseconds);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern bool ReadConsoleInputW(nint handle, out InputRecord record, uint count, out uint read);
}
