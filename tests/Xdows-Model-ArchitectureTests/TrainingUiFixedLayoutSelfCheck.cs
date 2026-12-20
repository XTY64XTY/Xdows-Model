using System.Text;
using System.Text.RegularExpressions;
using Xdows_Model_Config;
using Xdows_Model_Maker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// 固定布局自检：必须在真实控制台里运行（stdout 未重定向、窗口不小于 40x24），例如
/// powershell Start-Process -WindowStyle Hidden 启动并把 stderr 重定向到文件。
/// 把发给控制台的原始字符旁路保存到文件，校验收尾帧内容、恢复序列的先后顺序和每行的显示宽度。
/// 只驱动 TrainingUi，不触发任何训练。
/// </summary>
internal static class TrainingUiFixedLayoutSelfCheck
{
    private const string FrameStart = "\x1b[?25l\x1b[H";
    private const string Reset = "\x1b[0m";
    private const string RestoreCursor = "\x1b[?25h";
    private const string FrameEnd = "\x1b[0m\x1b[0J";
    private const string LogHintPrefix = "训练日志已保存至: ";

    /// <summary>
    /// 运行自检。结论写入 <c>capturePath + ".result.txt"</c>（隐藏窗口里 stdout/stderr 都看不到）：
    /// 返回 0 表示通过，3 表示因环境不满足而跳过，1 表示校验失败。
    /// <c>--ctrl-c</c>：会话进行中对自己发送 Ctrl+C，预期进程以 130 退出（独占隐藏控制台，不波及其它进程）；
    /// <c>--verify-ctrl-c</c>：只检查上一步捕获文件里的收尾顺序，不需要控制台。
    /// </summary>
    public static int Run(string capturePath, string[] modes)
    {
        string resultPath = capturePath + ".result.txt";
        try
        {
            string result = HasMode(modes, "--verify-ctrl-c")
                ? VerifyCtrlC(capturePath)
                : Execute(capturePath, raiseCtrlC: HasMode(modes, "--ctrl-c"));
            File.WriteAllText(resultPath, result, new UTF8Encoding(false));
            return result.StartsWith("PASS", StringComparison.Ordinal) ? 0 : 3;
        }
        catch (Exception ex)
        {
            File.WriteAllText(resultPath, $"FAIL: {ex.Message}", new UTF8Encoding(false));
            return 1;
        }
    }

    private static bool HasMode(string[] modes, string mode) =>
        modes.Contains(mode, StringComparer.OrdinalIgnoreCase);

    private static string Execute(string capturePath, bool raiseCtrlC)
    {
        if (Console.IsOutputRedirected)
            return "SKIP: stdout 被重定向（流式模式），固定布局自检需要在真实控制台中运行。";

        int width = Console.WindowWidth;
        int height = Console.WindowHeight;
        if (width < 40 || height < 24)
            return $"SKIP: 控制台窗口 {width}x{height} 小于 40x24（流式模式），固定布局自检未执行。";

        TextWriter console = Console.Out;
        using var capture = new StreamWriter(capturePath, false, new UTF8Encoding(false)) { AutoFlush = true };
        Console.SetOut(new TeeWriter(console, capture));

        var config = new TrainingConfig();
        var outcomes = new List<TrainingModelOutcome>();
        TrainingUi.BeginSession();
        TrainingUi.SessionHeader(new[] { "Standard", "Flash", "Pro" }, config);
        if (raiseCtrlC)
        {
            Console.WriteLine("Ctrl+C 之前的日志行"); // 中断前已产生的日志必须被归档
            Thread.Sleep(300); // 让采样回调先跑起来，再模拟 Ctrl+C
            // “忽略 Ctrl+C”标志会被子进程继承（例如从某些自动化宿主启动时）；正常启动的进程默认没有它，这里先清掉。
            SetConsoleCtrlHandler(IntPtr.Zero, false);
            if (!GenerateConsoleCtrlEvent(0, 0))
                throw new InvalidOperationException("GenerateConsoleCtrlEvent 失败。");
            Thread.Sleep(3000);
            throw new InvalidOperationException("收到 Ctrl+C 后 3 秒进程仍在运行：处理函数没有以 130 退出。");
        }
        for (int done = 0; done <= 100; done += 25)
            TrainingUi.LoadingProgress(true, done, 100);
        TrainingUi.LoadingCompleted(12, 34);
        TrainingUi.Stage("Standard", "训练 Standard 模型", 1, 3);
        Console.WriteLine("来自训练器的普通日志行");
        Console.Write("\r提取进度 50%");
        Console.Write("\r提取进度 100%");
        Console.WriteLine();
        TrainingUi.Success($"ML.NET 模型已保存至: {config.ModelPath}");
        TrainingUi.StageEnd("Standard", true, TimeSpan.FromSeconds(3));
        outcomes.Add(new TrainingModelOutcome("Standard", true, TimeSpan.FromSeconds(3), config.ModelPath, config.OnnxPath));
        TrainingUi.Stage("Flash", "训练 Flash 模型", 2, 3);
        TrainingUi.Error("Flash 模型训练失败，跳过预测测试。");
        TrainingUi.StageEnd("Flash", false, TimeSpan.FromSeconds(2), "示例：没有有效的训练数据");
        outcomes.Add(new TrainingModelOutcome("Flash", false, TimeSpan.FromSeconds(2), config.FlashModelPath, config.FlashOnnxPath));
        TrainingUi.Stage("Pro", "训练 Pro 混合特征模型", 3, 3);
        TrainingUi.StageEnd("Pro", true, TimeSpan.FromSeconds(4));
        outcomes.Add(new TrainingModelOutcome("Pro", true, TimeSpan.FromSeconds(4), config.ProModelPath, config.ProOnnxPath));
        TrainingUi.Summary(outcomes, TimeSpan.FromSeconds(9), 100);
        TrainingUi.WaitForKey("训练结束，按任意键退出...");
        Thread.Sleep(700); // 让系统占用采样至少重绘一次，确认定时器与日志渲染能共存
        TrainingUi.EndSession();

        Thread.Sleep(700); // 任何残留的延迟渲染 / 采样回调都会在这段窗口里暴露
        Console.SetOut(console);
        capture.Dispose();

        string raw = File.ReadAllText(capturePath, Encoding.UTF8);
        string trailing = Check(raw, width, height);
        foreach (string path in Directory.Exists(Path.Combine(AppContext.BaseDirectory, "training-logs"))
                     ? Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "training-logs"), "training-*.log")
                     : Array.Empty<string>())
        {
            try { File.Delete(path); }
            catch (IOException) { /* 自检日志清理失败不影响结论。 */ }
        }
        return $"PASS: 固定布局自检通过（{width}x{height}，{CountFrames(raw)} 帧）。原始输出：{capturePath}";
    }

    /// <returns>恢复光标之后写到控制台的文本（通常为空；日志路径已在训练输出区域显示）。</returns>
    private static string Check(string raw, int width, int height)
    {
        string trailing = CheckTeardown(raw, minFrames: 3);
        int restoreIndex = raw.LastIndexOf(RestoreCursor, StringComparison.Ordinal);
        string finalFrame = raw[raw.LastIndexOf(FrameStart, restoreIndex, StringComparison.Ordinal)..restoreIndex];
        // 恢复序列是 \x1b[0m\x1b[?25h：开头的重置不属于帧内容。
        if (finalFrame.EndsWith(Reset, StringComparison.Ordinal))
            finalFrame = finalFrame[..^Reset.Length];

        // 3. 收尾帧内容：摘要、阶段标记、阶段耗时与路径文件名都在，已结束的进度行不残留。
        string plain = TrainingUi.StripAnsi(finalFrame.Replace("\x1b[K", "").Replace(FrameEnd, ""));
        foreach (string expected in new[]
                 {
                     "训练摘要", "✓ Standard", "✗ Flash", "✓ Pro", "本阶段", "00:04",
                     "来自训练器的普通日志行", "示例：没有有效的训练数据", "训练结束，按任意键退出...",
                     "训练日志已保存至: …\\training-logs\\training-", "training-202"
                 })
        {
            if (!plain.Contains(expected))
                throw new InvalidOperationException($"收尾帧缺少“{expected}”。");
        }
        if (plain.Contains("提取进度"))
            throw new InvalidOperationException("收尾帧里残留了已结束的进度行。");
        if (plain.Contains(@"D:\Code\Xdows-Model\Xdows-Model-Maker\training-logs", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("日志提示仍然显示了完整目录路径。");

        // 4. 行结构：地址 1..height 连续；内容行与底线的显示宽度都正好等于窗口宽度，右边框才不会错位。
        MatchCollection rows = Regex.Matches(finalFrame, @"\x1b\[(\d+);1H\x1b\[K");
        if (rows.Count != height)
            throw new InvalidOperationException($"收尾帧应有 {height} 行，实际 {rows.Count} 行。");
        for (int i = 0; i < rows.Count; i++)
        {
            if (int.Parse(rows[i].Groups[1].Value) != i + 1)
                throw new InvalidOperationException($"收尾帧第 {i + 1} 个行地址是 {rows[i].Groups[1].Value}，应从 1 连续递增。");
            int end = i + 1 < rows.Count ? rows[i + 1].Index : finalFrame.Length;
            string content = finalFrame[(rows[i].Index + rows[i].Length)..end].Replace(FrameEnd, "");
            int visible = TrainingUi.VisibleLength(content);
            if (i < 8 ? visible > width : visible != width)
                throw new InvalidOperationException($"收尾帧第 {i + 1} 行显示宽度为 {visible} 列，窗口宽度 {width}。");
        }
        return trailing;
    }

    /// <summary>
    /// 收尾顺序检查：光标只恢复一次，恢复序列之后只允许“换行 + 一行日志归档提示”，
    /// 且收尾帧必须紧挨着恢复序列（同步绘制的最后一帧）并以“擦除到屏尾”结束。
    /// 返回恢复光标之后写到控制台的文本。
    /// </summary>
    private static string CheckTeardown(string raw, int minFrames)
    {
        int frames = CountFrames(raw);
        if (frames < minFrames)
            throw new InvalidOperationException($"整个会话只绘制了 {frames} 帧，固定布局没有生效。");

        int restoreIndex = raw.LastIndexOf(RestoreCursor, StringComparison.Ordinal);
        if (restoreIndex < 0)
            throw new InvalidOperationException("没有找到恢复光标序列。");
        if (raw.IndexOf(RestoreCursor, StringComparison.Ordinal) != restoreIndex)
            throw new InvalidOperationException("恢复光标序列出现了多次，说明会话中途退化或重复收尾。");
        string trailing = raw[(restoreIndex + RestoreCursor.Length)..];
        if (trailing != Environment.NewLine)
            throw new InvalidOperationException($"EndSession 后不应再单独输出日志提示，实际：{Escaped(trailing)}");

        int frameStart = raw.LastIndexOf(FrameStart, restoreIndex, StringComparison.Ordinal);
        if (frameStart < 0)
            throw new InvalidOperationException("没有找到完整帧。");
        string finalFrame = raw[frameStart..restoreIndex];
        // 恢复序列是 \x1b[0m\x1b[?25h：开头的重置不属于帧内容。
        if (finalFrame.EndsWith(Reset, StringComparison.Ordinal))
            finalFrame = finalFrame[..^Reset.Length];
        if (!finalFrame.EndsWith(FrameEnd, StringComparison.Ordinal))
            throw new InvalidOperationException("收尾帧与恢复光标序列之间夹着其它输出，收尾帧不是最后一帧。");
        return trailing;
    }

    /// <summary>检查 <c>--ctrl-c</c> 那一步留下的捕获文件：中断同样要正常收尾并归档日志。</summary>
    private static string VerifyCtrlC(string capturePath)
    {
        string raw = File.ReadAllText(capturePath, Encoding.UTF8);
        string trailing = CheckTeardown(raw, minFrames: 1);
        string logDirectory = Path.Combine(AppContext.BaseDirectory, "training-logs");
        string? logPath = Directory.Exists(logDirectory)
            ? Directory.GetFiles(logDirectory, "training-*.log").OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault()
            : null;
        string? archived = logPath != null && File.Exists(logPath) ? File.ReadAllText(logPath, Encoding.UTF8) : null;
        try
        {
            if (logPath != null)
                File.Delete(logPath);
        }
        catch (IOException)
        {
            // 自检产生的归档日志清理失败不影响结论。
        }
        if (archived == null)
            throw new InvalidOperationException($"Ctrl+C 收尾时没有归档会话日志：{logPath}");
        if (!archived.Contains("Ctrl+C 之前的日志行") || archived.Contains('\x1b'))
            throw new InvalidOperationException($"Ctrl+C 归档的会话日志内容错误：{Escaped(archived)}");
        return "PASS: Ctrl+C 收尾检查通过：光标只恢复一次，之后只有一行日志归档提示，中断前的日志已归档。";
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GenerateConsoleCtrlEvent(uint ctrlEvent, uint processGroupId);

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetConsoleCtrlHandler(IntPtr handlerRoutine, bool add);

    private static int CountFrames(string raw)
    {
        int count = 0;
        for (int index = 0; (index = raw.IndexOf(FrameStart, index, StringComparison.Ordinal)) >= 0; index += FrameStart.Length)
            count++;
        return count;
    }

    private static string Escaped(string text) => text.Replace("\x1b", "\\x1b").Replace("\r", "\\r").Replace("\n", "\\n");

    /// <summary>把发往控制台的字符同时写入捕获文件。</summary>
    private sealed class TeeWriter : TextWriter
    {
        private readonly TextWriter _console;
        private readonly TextWriter _capture;

        public TeeWriter(TextWriter console, TextWriter capture)
        {
            _console = console;
            _capture = capture;
        }

        public override Encoding Encoding => _console.Encoding;

        public override void Write(char value)
        {
            _console.Write(value);
            _capture.Write(value);
        }

        public override void Write(string? value)
        {
            _console.Write(value);
            _capture.Write(value);
        }

        public override void Flush()
        {
            _console.Flush();
            _capture.Flush();
        }
    }
}
