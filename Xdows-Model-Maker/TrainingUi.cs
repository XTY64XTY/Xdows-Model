using System.Diagnostics;
using System.Text;
using Xdows_Model_Config;

namespace Xdows_Model_Maker;

/// <summary>
/// 训练流程专用控制台界面：与主菜单一致的全屏固定布局
/// （渐变标题栏 + 会话信息框 + 阶段状态 + 滚动日志区）。
/// 训练期间各模块的 Console 输出会进入日志区并按语义着色；
/// 输出被重定向或终端过小时退化为纯文本流式输出。
/// </summary>
internal static class TrainingUi
{
    private const string Reset = "\x1b[0m";
    private const string Bold = "\x1b[1m";
    private const string Dim = "\x1b[2m";
    private const int RuleWidth = 64;
    private const int RightPaneWidth = 34;
    private const int RightPaneGap = 3;
    private const int MinTwoColumnWidth = RuleWidth + RightPaneGap + RightPaneWidth;
    private const int MaxLogLines = 2000;

    private static TextWriter OriginalOut = Console.Out;
    private static TextWriter OriginalError = Console.Error;
    private static readonly object Gate = new();
    private static bool _sessionActive;
    private static bool _fixedLayout;
    private static int _frameWidth;
    private static int _frameHeight;
    private static long _lastRenderTick;

    private static readonly string[] ModelNames = { "Flash", "Pro" };
    private static readonly Dictionary<string, ModelStageState> StageStates = new();
    internal static readonly List<string> LogLines = new();
    private static string _currentStage = "准备中…";
    private static string _progressText = "";
    private static string _headerModels = "";
    private static string _headerStarted = "";
    private static bool _loadingCompleted;
    private static int _infoBlackCount;
    private static int _infoWhiteCount;
    private static int _loadBlackDone;
    private static int _loadBlackTotal;
    private static int _loadWhiteDone;
    private static int _loadWhiteTotal;
    private static DateTime _sessionStartUtc;
    private static DateTime? _stageStartUtc;
    private static TimeSpan _stageElapsed;
    private static SystemUsageMonitor? _usageMonitor;
    private static CancellationTokenSource? _usageCts;
    private static Task? _usageLoop;
    private static double? _cpuPercent;
    private static ulong _memoryUsedBytes;
    private static ulong _memoryTotalBytes;
    private static long _processMemoryBytes;

    public static bool ColorsEnabled => !Console.IsOutputRedirected;

    /// <summary>系统 CPU/内存采样只有 Windows 实现。</summary>
    private static bool UsageAvailable => OperatingSystem.IsWindows();

    public static bool IsSessionActive => _sessionActive;

    private static string Fg(byte r, byte g, byte b) => $"\x1b[38;2;{r};{g};{b}m";
    private static readonly string Accent = Fg(125, 211, 252);
    private static readonly string Violet = Fg(192, 132, 252);
    private static readonly string Green = Fg(52, 211, 153);
    private static readonly string Amber = Fg(251, 191, 36);
    private static readonly string Red = Fg(248, 113, 113);
    private static readonly string Slate = Fg(148, 163, 184);
    private static readonly string Soft = Fg(203, 213, 225);
    private static readonly string Plain = Fg(226, 232, 240);

    public static string GradientLine(string text, int lineIndex)
    {
        if (!ColorsEnabled)
            return text;

        int width = Math.Max(1, text.Length);
        var builder = new StringBuilder(text.Length * 20);
        for (int column = 0; column < text.Length; column++)
        {
            if (text[column] == ' ')
            {
                builder.Append(' ');
                continue;
            }
            double hue = (column * 360.0 / width + lineIndex * 18.0) % 360.0;
            (int r, int g, int b) = HueToRgb(hue, 0.85, 0.62);
            builder.Append($"\x1b[38;2;{r};{g};{b}m{text[column]}");
        }
        builder.Append(Reset);
        return builder.ToString();
    }

    public static (int R, int G, int B) HueToRgb(double hue, double saturation, double lightness)
    {
        double c = (1 - Math.Abs(2 * lightness - 1)) * saturation;
        double h = hue / 60.0;
        double x = c * (1 - Math.Abs(h % 2 - 1));
        double r = 0, g = 0, b = 0;
        if (h < 1) { r = c; g = x; }
        else if (h < 2) { r = x; g = c; }
        else if (h < 3) { g = c; b = x; }
        else if (h < 4) { g = x; b = c; }
        else if (h < 5) { r = x; b = c; }
        else { r = c; b = x; }
        double m = lightness - c / 2.0;
        return ((int)Math.Round((r + m) * 255),
                (int)Math.Round((g + m) * 255),
                (int)Math.Round((b + m) * 255));
    }

    public static void BeginSession()
    {
        if (_sessionActive)
            return;
        _sessionActive = true;
        // 重新捕获标准输出，确保使用的是当前控制台编码（UTF-8）对应的写入器。
        OriginalOut = Console.Out;
        OriginalError = Console.Error;
        StageStates.Clear();
        LogLines.Clear();
        _progressText = "";
        _currentStage = "准备中…";
        _loadingCompleted = false;
        _infoBlackCount = 0;
        _infoWhiteCount = 0;
        _loadBlackDone = 0;
        _loadBlackTotal = 0;
        _loadWhiteDone = 0;
        _loadWhiteTotal = 0;
        _sessionStartUtc = DateTime.UtcNow;
        _stageStartUtc = null;
        _stageElapsed = TimeSpan.Zero;
        _cpuPercent = null;
        _memoryUsedBytes = 0;
        _memoryTotalBytes = 0;
        _processMemoryBytes = 0;
        _lastRenderTick = 0;

        _fixedLayout = false;
        if (ColorsEnabled)
        {
            try
            {
                _frameWidth = Console.WindowWidth;
                _frameHeight = Console.WindowHeight;
                _fixedLayout = _frameWidth >= 40 && _frameHeight >= 24;
            }
            catch
            {
                _fixedLayout = false;
            }
        }

        if (_fixedLayout)
        {
            OriginalOut.Write("\x1b[?25l\x1b[2J\x1b[3J\x1b[H");
            OriginalOut.Flush();
            _usageMonitor = new SystemUsageMonitor();
            _usageMonitor.Sample();
            // 采样循环可取消、可等待：EndSession 能确认回调已退出，再画收尾帧。
            var usageCts = new CancellationTokenSource();
            _usageCts = usageCts;
            _usageLoop = Task.Run(() => UsageLoopAsync(usageCts.Token));
        }
        Console.SetOut(new ThemedWriter(OriginalOut));
        // 标准错误同样进入日志区，否则第三方库写到 stderr 的信息在固定布局下看不到。
        Console.SetError(new ThemedWriter(OriginalError));
        Console.CancelKeyPress += OnCancelKeyPress;
    }

    private static async Task UsageLoopAsync(CancellationToken token)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(500));
        try
        {
            while (await timer.WaitForNextTickAsync(token).ConfigureAwait(false))
                RefreshUsage();
        }
        catch (OperationCanceledException)
        {
            // 会话结束：停止采样。
        }
    }

    private static void RefreshUsage()
    {
        if (!_sessionActive || !_fixedLayout || _usageMonitor == null)
            return;
        try
        {
            (double? cpu, ulong used, ulong total) = _usageMonitor.Sample();
            lock (Gate)
            {
                _cpuPercent = cpu;
                if (total > 0)
                {
                    _memoryUsedBytes = used;
                    _memoryTotalBytes = total;
                }
                try
                {
                    _processMemoryBytes = Environment.WorkingSet;
                }
                catch
                {
                    _processMemoryBytes = 0;
                }
                if (!_sessionActive)
                    return;
                Render();
            }
        }
        catch
        {
            // 系统采样失败不影响训练。
        }
    }

    public static void EndSession()
    {
        lock (Gate)
        {
            if (!_sessionActive)
                return;
            // 先置为非活动：之后的延迟渲染与采样回调直接返回，不会盖住收尾帧之后的屏幕。
            _sessionActive = false;
        }

        // 停止系统占用采样并等回调退出。回调需要拿 Gate，所以不能在锁内等待。
        CancellationTokenSource? usageCts = _usageCts;
        Task? usageLoop = _usageLoop;
        _usageCts = null;
        _usageLoop = null;
        try
        {
            usageCts?.Cancel();
            usageLoop?.Wait(TimeSpan.FromSeconds(2));
        }
        catch
        {
            // 采样循环异常不影响收尾。
        }

        try
        {
            Console.Out.Flush();
        }
        catch
        {
            // 结束时忽略刷新异常。
        }
        Console.CancelKeyPress -= OnCancelKeyPress;

        lock (Gate)
        {
            Console.SetOut(OriginalOut);
            Console.SetError(OriginalError);
            // 会话日志归档（流式模式同样生效）：此时摘要等收尾日志都已落入 LogLines。
            string logDirectory = Path.Combine(AppContext.BaseDirectory, "training-logs");
            string? logPath = WriteLogFile(logDirectory);
            if (logPath != null)
            {
                AppendLogCore($"  {Slate}训练日志已保存至: {CompactDisplayPath(logPath)}{Reset}");
                string? updatedLogPath = WriteLogFile(logDirectory);
                if (updatedLogPath != null && !string.Equals(updatedLogPath, logPath, StringComparison.OrdinalIgnoreCase))
                {
                    try { File.Delete(logPath); }
                    catch (IOException) { /* 旧版归档文件清理失败不影响会话结束。 */ }
                    logPath = updatedLogPath;
                }
            }
            if (_fixedLayout)
            {
                // 收尾帧同步绘制一次：摘要、日志路径与按键提示均留在训练输出区域。
                RenderCore(finalFrame: true);
                _fixedLayout = false;
                OriginalOut.Write("\x1b[0m\x1b[?25h");
                OriginalOut.WriteLine();
            }
            OriginalOut.Flush();
        }
    }

    /// <summary>
    /// 把本次会话的日志（去掉 ANSI 颜色序列）归档到 <paramref name="directory"/> 下的
    /// training-yyyyMMdd-HHmmss.log；没有日志或 IO 失败时返回 null，不影响训练流程。
    /// </summary>
    internal static string? WriteLogFile(string directory)
    {
        try
        {
            if (LogLines.Count == 0)
                return null;
            Directory.CreateDirectory(directory);
            string path = Path.Combine(directory, $"training-{DateTime.Now:yyyyMMdd-HHmmss}.log");
            File.WriteAllLines(path, LogLines.Select(StripAnsi), new UTF8Encoding(false));
            return path;
        }
        catch
        {
            // 日志归档失败不影响训练。
            return null;
        }
    }

    private static void OnCancelKeyPress(object? sender, ConsoleCancelEventArgs e)
    {
        // Ctrl+C：先正常收尾界面（恢复光标、归档日志），再以 130 退出。
        e.Cancel = true;
        try
        {
            EndSession();
        }
        catch
        {
            // 收尾失败也要退出，避免进程停在已失效的界面上。
        }
        Environment.Exit(130);
    }

    /// <summary>加载阶段：显示已加载数量与进度条。</summary>
    public static void LoadingProgress(bool isBlack, int done, int total)
    {
        lock (Gate)
        {
            if (isBlack)
            {
                _loadBlackDone = done;
                _loadBlackTotal = total;
            }
            else
            {
                _loadWhiteDone = done;
                _loadWhiteTotal = total;
            }
            _currentStage = "正在加载训练文件…";
            if (!_fixedLayout)
                return;
            Render();
        }
    }

    /// <summary>文件加载完成：标题栏切换为「基础训练信息」。</summary>
    public static void LoadingCompleted(int blackCount, int whiteCount)
    {
        lock (Gate)
        {
            _infoBlackCount = blackCount;
            _infoWhiteCount = whiteCount;
            _loadingCompleted = true;
            _progressText = "";
            _currentStage = "训练文件加载完成";
            if (!_fixedLayout)
                return;
            Render();
        }
    }

    public static void SessionHeader(string[] models, TrainingConfig config)
    {
        // StageStates 会在渲染时被枚举，这里与其它头部状态一起在锁内更新。
        lock (Gate)
        {
            StageStates.Clear();
            foreach (string model in models)
                StageStates[model] = ModelStageState.Pending;

            _headerModels = string.Join(" · ", models);
            _headerStarted = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
            _loadingCompleted = false;
            _loadBlackDone = 0;
            _loadBlackTotal = 0;
            _loadWhiteDone = 0;
            _loadWhiteTotal = 0;
        }

        if (!_fixedLayout)
        {
            WriteStream("");
            WriteStream($"{Violet}{Bold}╭─ 基础训练信息 {Violet}{new string('─', RuleWidth - 11)}╮{Reset}");
            WriteStream($"{Violet}│{Reset} {Soft}模型{Reset}    {Plain}{_headerModels}{Reset}");
            WriteStream($"{Violet}│{Reset} {Soft}黑样本{Reset}  {Plain}{config.BlackFolder}{Reset}");
            WriteStream($"{Violet}│{Reset} {Soft}白样本{Reset}  {Plain}{config.WhiteFolder}{Reset}");
            WriteStream($"{Violet}│{Reset} {Soft}开始于{Reset}  {Plain}{_headerStarted}{Reset}");
            WriteStream($"{Violet}╰{new string('─', RuleWidth)}╯{Reset}");
            return;
        }
        lock (Gate)
            Render();
    }

    public static void Stage(string modelName, string title, int index, int total)
    {
        lock (Gate)
        {
            _currentStage = $"[{index}/{total}] {title}";
            _stageStartUtc = DateTime.UtcNow;
            _stageElapsed = TimeSpan.Zero;
            if (StageStates.ContainsKey(modelName))
                StageStates[modelName] = ModelStageState.Running;
            AppendLogCore($"  {Accent}{Bold}▶ [{index}/{total}] {title}{Reset}");
            if (_fixedLayout)
                Render();
        }
    }

    /// <summary>阶段结束。<paramref name="failureMessage"/> 非空时作为失败原因写入日志区。</summary>
    public static void StageEnd(string modelName, bool succeeded, TimeSpan elapsed, string? failureMessage = null)
    {
        lock (Gate)
        {
            if (StageStates.ContainsKey(modelName))
                StageStates[modelName] = succeeded ? ModelStageState.Completed : ModelStageState.Failed;
            _currentStage = $"{modelName} {(succeeded ? "已完成" : "失败")} ({elapsed.TotalSeconds:F1}s)";
            _progressText = "";
            if (_stageStartUtc != null)
            {
                // 阶段已结束：右栏改为显示该阶段的最终耗时，不再继续计时。
                _stageElapsed = elapsed;
                _stageStartUtc = null;
            }
            if (!succeeded && !string.IsNullOrEmpty(failureMessage))
                AppendLogCore($"  {Red}✗ {failureMessage}{Reset}");
            if (_fixedLayout)
                Render();
        }
    }

    public static void WaitForKey(string message)
    {
        AppendLog($"  {Amber}{message}{Reset}");
        if (Console.IsInputRedirected || Console.IsOutputRedirected)
            return;
        try
        {
            Console.ReadKey(intercept: true);
        }
        catch (InvalidOperationException)
        {
            // 没有可读取的交互控制台时不阻止训练流程退出。
        }
    }

    public static void Success(string message) => AppendLog($"  {Green}✓ {message}{Reset}");
    public static void Warn(string message) => AppendLog($"  {Amber}! {message}{Reset}");
    public static void Error(string message) => AppendLog($"  {Red}✗ {message}{Reset}");
    public static void Info(string message) => AppendLog($"  {Slate}{message}{Reset}");

    public static void Summary(IReadOnlyList<TrainingModelOutcome> outcomes, TimeSpan elapsed, int totalSamples)
    {
        lock (Gate)
        {
            AppendLogCore($"  {Violet}{Bold}── 训练摘要 ──{Reset}");
            AppendLogCore($"  {Soft}样本总数{Reset}  {Plain}{totalSamples}{Reset}");
            AppendLogCore($"  {Soft}总耗时{Reset}    {Plain}{elapsed.TotalSeconds:F1}s{Reset}");
            if (outcomes.Count == 0)
            {
                AppendLogCore($"  {Amber}没有完成任何模型训练{Reset}");
            }
            foreach (TrainingModelOutcome outcome in outcomes)
            {
                string mark = outcome.Succeeded ? $"{Green}✓{Reset}" : $"{Red}✗{Reset}";
                string state = outcome.Succeeded ? $"{Green}已完成{Reset}" : $"{Red}失败{Reset}";
                AppendLogCore($"  {mark} {Plain}{outcome.Name,-10}{Reset} {state}  {Slate}{outcome.Elapsed.TotalSeconds:F1}s{Reset}");
                if (outcome.Succeeded)
                {
                    if (outcome.Metrics is TrainingMetrics metrics)
                        AppendLogCore($"      AUC {metrics.Auc:P4}  TPR {metrics.TruePositiveRate:P4}  FPR {metrics.FalsePositiveRate:P4}  阈值 {metrics.Threshold:F2}%  代价 {metrics.Cost:F1}");
                    AppendLogCore($"      {Slate}ML.NET{Reset} {Soft}{CompactDisplayPath(outcome.ModelPath)}{Reset}");
                    AppendLogCore($"      {Slate}ONNX  {Reset} {Soft}{CompactDisplayPath(outcome.OnnxPath)}{Reset}");
                }
            }
            _currentStage = "全部完成";
            if (_fixedLayout)
                Render();
        }
    }

    private static string CompactDisplayPath(string path)
    {
        string fileName = Path.GetFileName(path);
        return string.IsNullOrEmpty(fileName) ? path : $"…{Path.DirectorySeparatorChar}{fileName}";
    }

    private static void AppendLog(string styledLine)
    {
        lock (Gate)
        {
            AppendLogCore(styledLine);
            if (_fixedLayout)
                Render();
        }
    }

    /// <summary>
    /// 追加一条日志。固定布局下进入日志区；流式模式下只写不含 ANSI 的纯文本
    /// （截获写入器传入自己的输出目标），两种模式都保留在内存里供结束时归档。
    /// </summary>
    private static void AppendLogCore(string styledLine, TextWriter? stream = null)
    {
        LogLines.Add(styledLine);
        if (LogLines.Count > MaxLogLines)
            LogLines.RemoveRange(0, LogLines.Count - MaxLogLines);
        if (!_fixedLayout)
            (stream ?? OriginalOut).WriteLine(StripAnsi(styledLine));
    }

    private static void SetProgress(string styledText)
    {
        lock (Gate)
        {
            if (!_fixedLayout)
                return;
            _progressText = styledText;
            Render();
        }
    }

    private static void ClearProgress()
    {
        lock (Gate)
        {
            if (!_fixedLayout)
                return;
            if (string.IsNullOrEmpty(_progressText))
                return;
            _progressText = "";
            Render();
        }
    }

    private static void WriteStream(string line)
    {
        // 流式输出始终是纯文本（重定向到文件或终端过小时，ANSI 序列只会变成乱码）。
        OriginalOut.WriteLine(StripAnsi(line));
    }

    private static string Pos(int row) => $"\x1b[{row};1H";

    private static void Render()
    {
        if (!_fixedLayout)
            return;

        long now = Environment.TickCount64;
        if (now - _lastRenderTick < 33 && LogLines.Count > 0)
        {
            // 高频日志时合并渲染，避免闪烁。
            if (!_renderScheduled)
            {
                _renderScheduled = true;
                _ = Task.Delay(40).ContinueWith(_ =>
                {
                    _renderScheduled = false;
                    lock (Gate)
                        RenderCore();
                });
            }
            return;
        }
        _lastRenderTick = now;
        RenderCore();
    }

    private static void RenderCore(bool finalFrame = false)
    {
        // 会话结束后到达的延迟渲染/采样回调直接返回；只有 EndSession 的收尾帧例外。
        if (!_fixedLayout || (!_sessionActive && !finalFrame))
            return;
        try
        {
            // 终端尺寸每帧重新读取：窗口被拖动/缩放后布局随之重排，过小时退化为流式输出。
            if (!RefreshFrameSize())
                return;

            bool twoColumn = _frameWidth >= MinTwoColumnWidth;
            int rightWidth = twoColumn ? RightPaneWidth : 0;
            // 左栏占用右栏之外的剩余宽度（不再固定 64 列），单栏模式下占满整行。
            int leftWidth = twoColumn ? _frameWidth - RightPaneGap - rightWidth : _frameWidth;
            int totalWidth = twoColumn ? leftWidth + RightPaneGap + rightWidth : leftWidth;

            var frame = new StringBuilder(16384);
            frame.Append("\x1b[?25l\x1b[H");
            int row = 1;

            // 1. 渐变标题栏（内容固定，只生成一次：每帧约 290 个颜色序列）
            _banner ??= BuildBanner();
            foreach (string line in _banner)
                frame.Append(Pos(row++)).Append("\x1b[K").Append(line);

            int contentTop = row;
            int footerRow = _frameHeight;
            int contentHeight = Math.Max(1, footerRow - contentTop);
            var leftLines = BuildLeftLines(leftWidth, contentHeight);
            var rightLines = twoColumn ? BuildRightLines(rightWidth) : new List<string>();
            for (int i = 0; i < contentHeight; i++)
            {
                string left = i < leftLines.Count ? leftLines[i] : string.Empty;
                string line = PadAnsi(left, leftWidth);
                if (twoColumn)
                {
                    string right = i < rightLines.Count ? rightLines[i] : string.Empty;
                    line += new string(' ', RightPaneGap) + PadAnsi(right, rightWidth);
                }
                frame.Append(Pos(contentTop + i)).Append("\x1b[K").Append(line);
            }
            frame.Append(Pos(footerRow)).Append($"\x1b[K{Dim}{new string('─', Math.Max(2, totalWidth))}{Reset}");
            frame.Append("\x1b[0m\x1b[0J");
            OriginalOut.Write(frame.ToString());
            OriginalOut.Flush();
        }
        catch
        {
            // 渲染异常不应中断训练。
        }
    }

    private static bool _renderScheduled;
    private static string[]? _banner;

    private static string[] BuildBanner()
    {
        string border = "================================================================";
        return new[]
        {
            GradientLine(border, 0),
            GradientLine(@" __  __   _                      __  __           _      _ ", 1),
            GradientLine(@" \ \/ /__| | _____      _____   |  \/  | ___   __| | ___| |", 2),
            GradientLine(@"  \  // _` |/ _ \ \ /\ / / __|  | |\/| |/ _ \ / _` |/ _ \ |", 3),
            GradientLine(@"  /  \ (_| | (_) \ V  V /\__ \  | |  | | (_) | (_| |  __/ |", 4),
            GradientLine(@" /_/\_\__,_|\___/ \_/\_/ |___/  |_|  |_|\___/ \__,_|\___|_|", 5),
            $"{Dim}                                                  —— By Shiyi{Reset}",
            GradientLine(border, 6)
        };
    }

    /// <summary>每帧重新读取终端尺寸：变化时更新缓存并清屏重绘；缩到 40x24 以下时退化为流式输出。</summary>
    private static bool RefreshFrameSize()
    {
        try
        {
            int width = Console.WindowWidth;
            int height = Console.WindowHeight;
            if (width == _frameWidth && height == _frameHeight)
                return true;
            _frameWidth = width;
            _frameHeight = height;
            if (width < 40 || height < 24)
            {
                // 固定布局放不下：清掉旧帧、恢复光标后退化为流式输出。
                _fixedLayout = false;
                OriginalOut.Write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H");
                OriginalOut.WriteLine("终端窗口过小（需要至少 40x24），已切换为流式输出。");
                OriginalOut.Flush();
                return false;
            }
            OriginalOut.Write("\x1b[2J");
            return true;
        }
        catch
        {
            // 读不到尺寸时沿用缓存继续绘制。
            return true;
        }
    }

    private static List<string> BuildLeftLines(int width, int height)
    {
        var lines = new List<string>(height);
        lines.Add(StageStatusLine());

        if (!_loadingCompleted)
        {
            // 进度条保持原来的最大长度（64 列），不随宽屏拉伸。
            int barLineWidth = Math.Min(width, RuleWidth);
            lines.Add(ProgressLine("黑样本", _loadBlackDone, _loadBlackTotal, barLineWidth, Accent));
            lines.Add(ProgressLine("白样本", _loadWhiteDone, _loadWhiteTotal, barLineWidth, Green));
        }

        const string logTitle = " 训练输出 ";
        int logPad = Math.Max(2, width - VisibleLength(logTitle) - 2);
        lines.Add($"{Slate}──{logTitle}{new string('─', logPad)}{Reset}");

        int footerRows = string.IsNullOrEmpty(_progressText) ? 1 : 2;
        int capacity = Math.Max(1, height - lines.Count - footerRows);
        int start = Math.Max(0, LogLines.Count - capacity);
        for (int i = start; i < LogLines.Count && lines.Count < height - footerRows; i++)
            lines.Add(TruncateLogLine(LogLines[i], width));

        if (!string.IsNullOrEmpty(_progressText))
        {
            while (lines.Count < height - 1)
                lines.Add(string.Empty);
            lines.Add(TruncateLogLine(_progressText, width));
        }
        return lines;
    }

    private static List<string> BuildRightLines(int width)
    {
        var lines = new List<string>();

        string infoTitle = _loadingCompleted ? " 基础训练信息 " : " 开始训练会话 ";
        lines.Add(BoxTop(width, Violet, infoTitle));
        lines.Add(BoxLine(width, Violet, "模型", _headerModels));
        lines.Add(BoxLine(width, Violet, "黑样本", _loadingCompleted ? $"{_infoBlackCount} 个文件" : "加载中…"));
        lines.Add(BoxLine(width, Violet, "白样本", _loadingCompleted ? $"{_infoWhiteCount} 个文件" : "加载中…"));
        lines.Add(BoxLine(width, Violet, "开始时间", _headerStarted));
        lines.Add(BoxBottom(width, Violet));
        lines.Add(string.Empty);

        lines.Add(BoxTop(width, Accent, " 系统占用 "));
        string cpuText = !UsageAvailable
            ? "不可用"
            : _cpuPercent is { } cpu ? $"{cpu:F1}%" : "采样中…";
        lines.Add(BoxLine(width, Accent, "CPU", cpuText));
        string memoryText = !UsageAvailable
            ? "不可用"
            : _memoryTotalBytes > 0
                ? $"{_memoryUsedBytes / 1073741824.0:F1}/{_memoryTotalBytes / 1073741824.0:F1}GB {_memoryUsedBytes * 100.0 / _memoryTotalBytes:F0}%"
                : "采样中…";
        lines.Add(BoxLine(width, Accent, "内存", memoryText));
        string processText = _processMemoryBytes > 0
            ? $"{_processMemoryBytes / 1048576.0:F0} MB"
            : "采样中…";
        lines.Add(BoxLine(width, Accent, "本进程", processText));
        lines.Add(BoxLine(width, Accent, "已运行", FormatElapsed(DateTime.UtcNow - _sessionStartUtc)));
        lines.Add(BoxLine(width, Accent, "本阶段", StageElapsedText()));
        lines.Add(BoxBottom(width, Accent));
        return lines;
    }

    /// <summary>当前阶段已运行时间；阶段结束后显示该阶段的最终耗时，开始前显示占位符。</summary>
    private static string StageElapsedText()
    {
        if (_stageStartUtc is { } start)
            return FormatElapsed(DateTime.UtcNow - start);
        return _stageElapsed > TimeSpan.Zero ? FormatElapsed(_stageElapsed) : "--:--";
    }

    private static string FormatElapsed(TimeSpan elapsed)
    {
        if (elapsed.TotalHours >= 1)
            return $"{(int)elapsed.TotalHours:D2}:{elapsed.Minutes:D2}:{elapsed.Seconds:D2}";
        return $"{elapsed.Minutes:D2}:{elapsed.Seconds:D2}";
    }

    private static string BuildBar(double ratio, int width, string color)
    {
        ratio = Math.Clamp(ratio, 0.0, 1.0);
        int filled = (int)Math.Round(ratio * width);
        return $"{color}{new string('█', filled)}{Reset}{Slate}{new string('░', Math.Max(0, width - filled))}{Reset}";
    }

    private static string ProgressLine(string label, int done, int total, int width, string color)
    {
        double ratio = total > 0 ? (double)done / total : 0;
        string percent = $"{ratio * 100:F0}".PadLeft(3);
        string counts = $"{done}/{total} {percent}%";
        int barWidth = Math.Max(4, width - VisibleLength(label) - counts.Length - 7);
        string bar = BuildBar(ratio, barWidth, color);
        string line = $" {Soft}{label}{Reset} [{bar}] {Plain}{counts}{Reset}";
        return ratio >= 1.0 ? $"{color}{line}{Reset}" : line;
    }

    private static string BoxTop(int width, string color, string title)
    {
        int inner = Math.Max(4, width - 2);
        int titleWidth = VisibleLength(title);
        int pad = Math.Max(1, inner - titleWidth - 1);
        return $"{color}{Bold}╭─{title}{new string('─', pad)}╮{Reset}";
    }

    private static string BoxBottom(int width, string color)
    {
        int inner = Math.Max(4, width - 2);
        return $"{color}╰{new string('─', inner)}╯{Reset}";
    }

    private static string BoxLine(int width, string color, string label, string value)
    {
        int inner = Math.Max(4, width - 2);
        int labelWidth = VisibleLength(label);
        int labelColumn = Math.Max(labelWidth + 1, 8);
        string gap = new string(' ', labelColumn - labelWidth);
        int prefixWidth = 1 + labelColumn;
        int bodyBudget = Math.Max(2, inner - prefixWidth);
        string clipped = TruncateAnsi(value, bodyBudget);
        int used = VisibleLength(clipped);
        string tail = new string(' ', Math.Max(0, inner - prefixWidth - used));
        return $"{color}│{Reset} {color}{label}{Reset}{gap}{Plain}{clipped}{Reset}{tail}{color}│{Reset}";
    }

    internal static string PadAnsi(string text, int width)
    {
        string clipped = TruncateAnsi(text, width);
        int used = VisibleLength(clipped);
        return used < width ? clipped + new string(' ', width - used) : clipped;
    }

    private static string StageStatusLine()
    {
        var chips = new List<string>();
        foreach (string name in ModelNames)
        {
            if (!StageStates.TryGetValue(name, out ModelStageState state))
                continue;
            chips.Add(state switch
            {
                ModelStageState.Running => $"{Amber}● {name}{Reset}",
                ModelStageState.Completed => $"{Green}✓ {name}{Reset}",
                ModelStageState.Failed => $"{Red}✗ {name}{Reset}",
                _ => $"{Slate}○ {name}{Reset}"
            });
        }
        string chipText = string.Join(" ", chips);
        return $" {Accent}{Bold}阶段{Reset} {chipText}  {Soft}当前：{Plain}{_currentStage}{Reset}";
    }

    internal static int VisibleLength(string text)
    {
        int length = 0;
        bool inEscape = false;
        foreach (char c in text)
        {
            if (inEscape)
            {
                if (c == 'm')
                    inEscape = false;
                continue;
            }
            if (c == '\x1b')
            {
                inEscape = true;
                continue;
            }
            length += IsWide(c) ? 2 : 1;
        }
        return length;
    }

    private static bool IsWide(char c)
    {
        return c >= 0x1100 && c <= 0x115F || c >= 0x2E80 && c <= 0xA4CF ||
               c >= 0xAC00 && c <= 0xD7A3 || c >= 0xF900 && c <= 0xFAFF ||
               c >= 0xFE30 && c <= 0xFE4F || c >= 0xFF00 && c <= 0xFF60 ||
               c >= 0xFFE0 && c <= 0xFFE6;
    }

    internal static string StripAnsi(string text)
    {
        if (!text.Contains('\x1b'))
            return text;
        var builder = new StringBuilder(text.Length);
        bool inEscape = false;
        foreach (char c in text)
        {
            if (inEscape)
            {
                if (c == 'm')
                    inEscape = false;
                continue;
            }
            if (c == '\x1b')
            {
                inEscape = true;
                continue;
            }
            builder.Append(c);
        }
        return builder.ToString();
    }

    internal static string TruncateAnsi(string text, int maxWidth)
    {
        if (maxWidth <= 0 || VisibleLength(text) <= maxWidth)
            return text;

        var builder = new StringBuilder(text.Length);
        int width = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c == '\x1b')
            {
                int end = text.IndexOf('m', i);
                if (end < 0)
                    break;
                builder.Append(text, i, end - i + 1);
                i = end;
                continue;
            }
            int charWidth = IsWide(c) ? 2 : 1;
            if (width + charWidth > maxWidth)
                break;
            builder.Append(c);
            width += charWidth;
        }
        builder.Append(Reset);
        return builder.ToString();
    }

    private static readonly char[] PathSeparators = { '\\', '/' };

    /// <summary>
    /// 日志行超宽时截断：看起来是“说明: 路径”的行保留行首说明和路径尾部（文件名），
    /// 中间用省略号代替；其余行保持从头截断。
    /// </summary>
    internal static string TruncateLogLine(string text, int maxWidth)
    {
        if (maxWidth <= 2 || VisibleLength(text) <= maxWidth)
            return TruncateAnsi(text, maxWidth);

        string plain = StripAnsi(text);
        int pathStart = FindPathStart(plain);
        if (pathStart < 0)
            return TruncateAnsi(text, maxWidth);

        int fileNameStart = plain.LastIndexOfAny(PathSeparators) + 1;
        string fileName = plain[fileNameStart..];
        int fileNameWidth = VisibleLength(fileName);
        int prefixWidth = VisibleLength(plain[..pathStart]);
        bool keepHead = fileNameWidth + prefixWidth + 2 <= maxWidth;
        int tailBudget = keepHead
            ? Math.Max(fileNameWidth, maxWidth - prefixWidth - 2)
            : Math.Max(fileNameWidth, maxWidth - 1);

        int tailStart = plain.Length;
        int tailWidth = 0;
        while (tailStart > pathStart)
        {
            int previous = tailStart - 1;
            int charWidth = IsWide(plain[previous]) ? 2 : 1;
            if (tailWidth + charWidth > tailBudget)
                break;
            tailWidth += charWidth;
            tailStart = previous;
        }

        string head = keepHead ? ColorsBefore(text, pathStart) + plain[..pathStart] : string.Empty;
        return $"{head}{Dim}…{Reset}{ColorsBefore(text, tailStart)}{plain[tailStart..]}{Reset}";
    }

    /// <summary>判断纯文本是否以“路径\文件名.扩展名”结尾；是则返回路径起点，否则返回 -1。</summary>
    private static int FindPathStart(string plain)
    {
        int separator = plain.LastIndexOfAny(PathSeparators);
        if (separator <= 0 || plain.IndexOf('.', separator + 1) <= separator)
            return -1;
        // 路径起点取最后一个空格之后（“已保存至: D:\a\b.zip” → D 处）；没有空格则整行都是路径。
        return plain.LastIndexOf(' ', separator) + 1;
    }

    /// <summary>收集 <paramref name="styled"/> 中前 <paramref name="plainCount"/> 个可见字符之前的全部 SGR 序列，供截断后沿用原颜色。</summary>
    private static string ColorsBefore(string styled, int plainCount)
    {
        if (plainCount <= 0)
            return string.Empty;
        var builder = new StringBuilder();
        int visible = 0;
        for (int i = 0; i < styled.Length; i++)
        {
            if (styled[i] != '\x1b')
            {
                if (visible >= plainCount)
                    break;
                visible++;
                continue;
            }
            int end = styled.IndexOf('m', i);
            if (end < 0)
                break;
            builder.Append(styled, i, end - i + 1);
            i = end;
        }
        return builder.ToString();
    }

    internal static string StyleOutputLine(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return "";

        string trimmed = raw.Trim();
        string indent = raw[..(raw.Length - raw.TrimStart().Length)];

        if (IsRuleLine(trimmed))
        {
            if (trimmed.StartsWith("===") || trimmed.StartsWith("***"))
                return $"{Fg(56, 189, 248)}{new string('─', RuleWidth)}{Reset}";
            return $"{Slate}{raw}{Reset}";
        }

        if (trimmed.StartsWith("===") || trimmed.StartsWith("***"))
            return $"{Accent}{Bold}▌ {trimmed.Trim('=', '*', ' ')}{Reset}";

        if (trimmed.Contains("特征缓存"))
        {
            if (trimmed.Contains("未命中"))
                return $"{indent}{Amber}{raw.TrimStart()}{Reset}";
            if (trimmed.Contains("命中"))
                return $"{indent}{Green}{raw.TrimStart()}{Reset}";
            return $"{indent}{Accent}{raw.TrimStart()}{Reset}";
        }

        // “失败 0”是成功结果（如“提取 10 个，失败 0 个”），不按错误着色。
        string failureText = trimmed.Replace("失败 0", "");
        if (failureText.Contains("错误") || failureText.Contains("失败") || failureText.Contains("中止") ||
            failureText.Contains("异常") || failureText.Contains("堆栈") || failureText.Contains("Exception"))
            return $"{indent}{Red}{raw.TrimStart()}{Reset}";

        if (trimmed.Contains("警告") || trimmed.StartsWith("提示：") || trimmed.StartsWith("提示:"))
            return $"{indent}{Amber}{raw.TrimStart()}{Reset}";

        if (trimmed.Contains("训练完成") || trimmed.Contains("保存成功") || trimmed.Contains("导出成功") ||
            trimmed.Contains("完成！") || trimmed.StartsWith("✓") || trimmed.Contains("已保存至") ||
            trimmed.Contains("已复制至"))
            return $"{indent}{Green}{raw.TrimStart()}{Reset}";

        if (trimmed.StartsWith("开始训练") || trimmed.StartsWith("正在训练") || trimmed.StartsWith("正在构建"))
            return $"{indent}{Violet}{Bold}{raw.TrimStart()}{Reset}";

        if (trimmed.StartsWith("正在") || trimmed.Contains("进度") || trimmed.Contains("耗时") ||
            trimmed.Contains("加载完成") || trimmed.Contains("切分"))
            return $"{indent}{Slate}{raw.TrimStart()}{Reset}";

        if (trimmed.StartsWith("文件：") || trimmed.StartsWith("实际标签") || trimmed.StartsWith("预测标签") ||
            trimmed.StartsWith("预测概率") || trimmed.StartsWith("预测分数") || trimmed.StartsWith("判毒阈值"))
            return $"{indent}{Soft}{raw.TrimStart()}{Reset}";

        if (trimmed.StartsWith("对部分样本进行"))
            return $"{indent}{Accent}{raw.TrimStart()}{Reset}";

        return raw.StartsWith("  ") ? $"{Soft}{raw}{Reset}" : $"{Plain}{raw}{Reset}";
    }

    private static bool IsRuleLine(string trimmed)
    {
        if (trimmed.Length < 3)
            return false;
        char first = trimmed[0];
        if (first != '=' && first != '*')
            return false;
        foreach (char c in trimmed)
        {
            if (c != first)
                return false;
        }
        return true;
    }

    private enum ModelStageState
    {
        Pending,
        Running,
        Completed,
        Failed
    }

    /// <summary>把训练期间各模块的 Console 输出按语义着色并送入日志区/流式输出。</summary>
    internal sealed class ThemedWriter : TextWriter
    {
        private readonly TextWriter _inner;
        private readonly StringBuilder _buffer = new();
        private readonly object _gate = new();
        // 是否处于“\r 进度段”内：段中的文本只刷新状态行，不作为普通日志行。
        private bool _inProgressSegment;

        public ThemedWriter(TextWriter inner)
        {
            _inner = inner;
        }

        public override Encoding Encoding => _inner.Encoding;

        public override void Write(char value)
        {
            Write(value switch
            {
                '\n' => NewLine,
                _ => value.ToString()
            });
        }

        public override void Write(string? value)
        {
            if (string.IsNullOrEmpty(value))
                return;

            lock (_gate)
            {
                foreach (char c in value)
                {
                    if (c == '\r')
                    {
                        // \r 开启一个进度段。已在进度段中：先把上一段刷到状态行；
                        // 普通文本后紧跟 \r（如 "text\r\n"）：按普通日志行落下，不能丢。
                        if (_inProgressSegment)
                            FlushProgress();
                        else if (_buffer.Length > 0)
                            FlushLine();
                        _inProgressSegment = true;
                        continue;
                    }

                    if (c == '\n')
                    {
                        if (_inProgressSegment)
                        {
                            // 进度段以 \r\n 结束（最后一段已在 \r 时刷新为进度）：只收尾，不作为日志行。
                            _inProgressSegment = false;
                            if (_buffer.Length == 0)
                            {
                                FinishProgress();
                                continue;
                            }
                            // 缓冲非空：进度文本后直接跟了 WriteLine 的正文（中间没有换行），按普通日志行保留。
                        }
                        FlushLine();
                        continue;
                    }

                    _buffer.Append(c);
                }
            }
        }

        private void FlushLine()
        {
            string line = _buffer.ToString();
            _buffer.Clear();
            if (!_fixedLayout)
            {
                lock (Gate)
                    AppendLogCore(line, _inner);
                return;
            }
            lock (Gate)
            {
                _progressText = "";
                AppendLogCore(ColorsEnabled ? StyleOutputLine(line) : StripAnsi(line));
                Render();
            }
        }

        /// <summary>把缓冲中的进度文本刷到状态行；流式模式下写成一行纯文本。</summary>
        private void FlushProgress()
        {
            if (_buffer.Length == 0)
                return;
            string line = _buffer.ToString();
            _buffer.Clear();
            if (!_fixedLayout)
            {
                WritePlainLine(line);
                return;
            }
            SetProgress($"{Accent}{line}{Reset}");
        }

        private void FinishProgress()
        {
            if (_fixedLayout)
                ClearProgress();
        }

        private void WritePlainLine(string text)
        {
            _inner.WriteLine(StripAnsi(text));
            _inner.Flush();
        }

        public override void Flush()
        {
            lock (_gate)
            {
                if (_buffer.Length > 0)
                {
                    // 没有换行的半行文本：作为状态行显示，不进入日志区。
                    string line = _buffer.ToString();
                    _buffer.Clear();
                    if (!_fixedLayout)
                        WritePlainLine(line);
                    else
                        SetProgress(ColorsEnabled ? StyleOutputLine(line) : StripAnsi(line));
                }
                _inner.Flush();
            }
        }
    }
}

internal readonly record struct TrainingModelOutcome(
    string Name,
    bool Succeeded,
    TimeSpan Elapsed,
    string ModelPath,
    string OnnxPath,
    TrainingMetrics? Metrics = null);
