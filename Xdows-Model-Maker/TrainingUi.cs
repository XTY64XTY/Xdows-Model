using System.Text;
using Xdows_Model_Config;

namespace Xdows_Model_Maker;

/// <summary>
/// 训练流程专用控制台界面：固定会话状态与进度，按终端宽度排列日志和系统占用。
/// 训练期间各模块的 Console 输出会进入日志区并按语义着色；
/// 输出被重定向或终端过小时退化为纯文本流式输出。
/// </summary>
internal static class TrainingUi
{
    internal const string Reset = "\x1b[0m";
    internal const string Bold = "\x1b[1m";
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
    private static TimeSpan? _sessionElapsed;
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
    internal static readonly string Accent = Fg(125, 211, 252);
    private static readonly string Violet = Fg(192, 132, 252);
    internal static readonly string Green = Fg(52, 211, 153);
    internal static readonly string Amber = Fg(251, 191, 36);
    private static readonly string Red = Fg(248, 113, 113);
    internal static readonly string Slate = Fg(148, 163, 184);
    internal static readonly string Soft = Fg(203, 213, 225);
    internal static readonly string Plain = Fg(226, 232, 240);
    private static readonly string Rule = Fg(71, 85, 105);

    internal const int BannerWidth = 64;
    private static readonly string[] Wordmark =
    [
        $@"{Accent} __  __   _                    {Green}  __  __           _      _ {Reset}",
        $@"{Accent} \ \/ /__| | _____      _____  {Green} |  \/  | ___   __| | ___| |{Reset}",
        $@"{Accent}  \  // _` |/ _ \ \ /\ / / __| {Green} | |\/| |/ _ \ / _` |/ _ \ |{Reset}",
        $@"{Accent}  /  \ (_| | (_) \ V  V /\__ \ {Green} | |  | | (_) | (_| |  __/ |{Reset}",
        $@"{Accent} /_/\_\__,_|\___/ \_/\_/ |___/ {Green} |_|  |_|\___/ \__,_|\___|_|{Reset}"
    ];

    internal static IEnumerable<string> Banner(int width, bool framed)
    {
        string indent = new(' ', (width - BannerWidth) / 2);
        string border = $"{indent}{Rule}{new string('─', BannerWidth)}{Reset}";
        if (framed)
            yield return border;
        foreach (string line in Wordmark)
            yield return indent + "  " + line;
        if (framed)
        {
            yield return string.Empty;
            yield return $"{indent}{Slate}{"By Shiyi",62}{Reset}";
            yield return border;
        }
    }

    internal static string Header(int width, string title, string detail)
    {
        string brand = $"{Green}▌ {Bold}{Accent}Xdows {Green}Model{Reset}";
        string full = $"{brand} {Slate}/{Reset} {Bold}{Plain}{title}{Reset}";
        return Pair(width, VisibleLength(full) + VisibleLength(detail) + 2 <= width ? full : brand, detail);
    }

    internal static string Pair(int width, string left, string right)
    {
        int gap = width - VisibleLength(left) - VisibleLength(right);
        return gap < 1 ? TruncateAnsi(left, width) : left + new string(' ', gap) + right;
    }

    internal static string Section(int width, string title)
    {
        string label = $"{Accent}── {Bold}{title}{Reset} ";
        return $"{label}{Rule}{new string('─', Math.Max(0, width - VisibleLength(label)))}{Reset}";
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
        _lastFrame = null;
        _progressText = "";
        _currentStage = "准备中…";
        _loadingCompleted = false;
        _infoBlackCount = 0;
        _infoWhiteCount = 0;
        _loadBlackDone = 0;
        _loadBlackTotal = -1;
        _loadWhiteDone = 0;
        _loadWhiteTotal = -1;
        _sessionStartUtc = DateTime.UtcNow;
        _sessionElapsed = null;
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
            OriginalOut.Write("\x1b[?25l\x1b[2J\x1b[H");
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

    public static void EndSession(string? exitPrompt = null)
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
            string? logPath = WriteLogFile(logDirectory, includeHint: true);
            if (logPath != null)
            {
                string hint = LogHint(logPath);
                if (_fixedLayout && VisibleLength(hint) > _frameWidth)
                {
                    int split = hint.LastIndexOf(Path.DirectorySeparatorChar) + 1;
                    AppendLogCore($"{Slate}{hint[..split]}{Reset}");
                    AppendLogCore($"    {Plain}{hint[split..]}{Reset}");
                }
                else
                    AppendLogCore($"{Slate}{hint}{Reset}");
            }
            if (exitPrompt != null)
                AppendLogCore($"  {Amber}{exitPrompt}{Reset}");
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

        if (exitPrompt != null && !Console.IsInputRedirected && !Console.IsOutputRedirected)
        {
            try { Console.ReadKey(intercept: true); }
            catch (InvalidOperationException) { /* 终端已关闭。 */ }
        }
    }

    private static string LogHint(string path) =>
        $"  训练日志已保存至: {Path.Combine("…", "training-logs", Path.GetFileName(path))}";

    /// <summary>
    /// 把本次会话的日志（去掉 ANSI 颜色序列）归档到 <paramref name="directory"/> 下的
    /// training-yyyyMMdd-HHmmss.log；没有日志或 IO 失败时返回 null，不影响训练流程。
    /// </summary>
    internal static string? WriteLogFile(string directory, bool includeHint = false)
    {
        try
        {
            if (LogLines.Count == 0)
                return null;
            Directory.CreateDirectory(directory);
            string path = Path.Combine(directory, $"training-{DateTime.Now:yyyyMMdd-HHmmss}.log");
            IEnumerable<string> lines = LogLines.Select(StripAnsi);
            File.WriteAllLines(path, includeHint ? lines.Append(LogHint(path)) : lines, new UTF8Encoding(false));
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
            _loadBlackTotal = -1;
            _loadWhiteDone = 0;
            _loadWhiteTotal = -1;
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
                // 阶段结束后保留最终耗时。
                _stageElapsed = elapsed;
                _stageStartUtc = null;
            }
            if (!succeeded && !string.IsNullOrEmpty(failureMessage))
                AppendLogCore($"  {Red}✗ {failureMessage}{Reset}");
            if (_fixedLayout)
                Render();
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
                    {
                        string rates = $"AUC {metrics.Auc:P4}  TPR {metrics.TruePositiveRate:P4}";
                        string errors = $"FPR {metrics.FalsePositiveRate:P4}";
                        string threshold = $"阈值 {metrics.Threshold:F2}%  代价 {metrics.Cost:F1}";
                        if (_fixedLayout && LogWidth < VisibleLength($"      {rates}  {errors}  {threshold}"))
                        {
                            AppendLogCore($"    {rates}");
                            AppendLogCore($"    {errors}");
                            AppendLogCore($"    {threshold}");
                        }
                        else
                            AppendLogCore($"      {rates}  {errors}  {threshold}");
                    }
                    AppendLogCore($"      {Slate}ML.NET{Reset} {Soft}{CompactDisplayPath(outcome.ModelPath)}{Reset}");
                    AppendLogCore($"      {Slate}ONNX  {Reset} {Soft}{CompactDisplayPath(outcome.OnnxPath)}{Reset}");
                }
            }
            _sessionElapsed = DateTime.UtcNow - _sessionStartUtc;
            int passed = outcomes.Count(outcome => outcome.Succeeded);
            int failed = outcomes.Count - passed;
            _currentStage = outcomes.Count == 0 ? $"{Amber}未完成训练" :
                failed == 0 ? $"{Green}全部成功  {passed}/{outcomes.Count}" :
                passed == 0 ? $"{Red}训练失败  {failed} 个失败" :
                $"{Amber}部分失败  {passed} 成功 · {failed} 失败";
            _progressText = "";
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
    private static int LogWidth => _frameWidth >= MinTwoColumnWidth ? _frameWidth - RightPaneGap - RightPaneWidth : _frameWidth;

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
            int leftWidth = LogWidth;
            string elapsed = FormatElapsed(_sessionElapsed ?? DateTime.UtcNow - _sessionStartUtc);
            var rows = new string[_frameHeight];
            int contentTop = 0;
            string duration = $"{Slate}已运行 {Plain}{elapsed}{Reset} ";
            string stageTime = $"{Slate}本阶段 {Plain}{StageElapsedText()}{Reset} ";
            if (_frameWidth >= BannerWidth)
            {
                foreach (string line in Banner(_frameWidth, framed: _frameHeight >= 28))
                    rows[contentTop++] = line;
                stageTime = duration + "  " + stageTime;
            }
            else
                rows[contentTop++] = Header(_frameWidth, "模型训练", duration);
            rows[contentTop++] = Pair(_frameWidth, StageStatusLine(), stageTime);
            int contentHeight = _frameHeight - contentTop - (twoColumn ? 0 : 1);
            var leftLines = BuildLeftLines(leftWidth, contentHeight, twoColumn);
            var rightLines = twoColumn ? BuildRightLines(RightPaneWidth) : null;
            for (int i = 0; i < contentHeight; i++)
            {
                string line = i < leftLines.Count ? leftLines[i] : string.Empty;
                if (rightLines != null && i < rightLines.Count)
                    line = PadAnsi(line, leftWidth) + new string(' ', RightPaneGap) + rightLines[i];
                rows[i + contentTop] = line;
            }
            if (!twoColumn)
                rows[^1] = CompactUsageLine();

            // 只有发生变化的行才需要刷新；缩放和收尾时始终输出完整的一帧。
            var frame = new StringBuilder();
            for (int i = 0; i < rows.Length; i++)
            {
                if (!finalFrame && _lastFrame != null && rows[i] == _lastFrame[i])
                    continue;
                if (frame.Length == 0)
                    frame.Append("\x1b[?25l\x1b[H");
                frame.Append(Pos(i + 1)).Append("\x1b[K").Append(PadAnsi(rows[i], _frameWidth));
            }
            if (frame.Length == 0)
                return;
            frame.Append(Reset);
            if (finalFrame)
                frame.Append("\x1b[0J");
            OriginalOut.Write(frame.ToString());
            OriginalOut.Flush();
            _lastFrame = rows;
        }
        catch
        {
            // 渲染异常不应中断训练。
        }
    }

    private static bool _renderScheduled;
    private static string[]? _lastFrame;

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
            _lastFrame = null;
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

    private static List<string> BuildLeftLines(int width, int height, bool twoColumn)
    {
        var lines = new List<string>(height) { $" {Accent}› {Bold}{Plain}{_currentStage}{Reset}" };

        if (!_loadingCompleted)
        {
            lines.Add(ProgressLine("黑样本", _loadBlackDone, _loadBlackTotal, width, Accent));
            lines.Add(ProgressLine("白样本", _loadWhiteDone, _loadWhiteTotal, width, Green));
        }
        else if (!twoColumn)
        {
            lines.Add($" {Slate}黑样本 {Accent}{_infoBlackCount:N0}  {Slate}白样本 {Green}{_infoWhiteCount:N0}{Reset}");
        }

        lines.Add(Section(width, "训练输出"));
        int capacity = height - lines.Count - (string.IsNullOrEmpty(_progressText) ? 0 : 1);
        for (int i = Math.Max(0, LogLines.Count - capacity); i < LogLines.Count; i++)
            lines.Add(TruncateLogLine(LogLines[i], width));

        if (!string.IsNullOrEmpty(_progressText))
        {
            while (lines.Count < height - 1)
                lines.Add(string.Empty);
            lines.Add(TruncateLogLine(_progressText, width));
        }
        return lines;
    }

    private static double? MemoryPercent => _memoryTotalBytes > 0 ? _memoryUsedBytes * 100.0 / _memoryTotalBytes : null;
    private static string ProcessMemory => _processMemoryBytes > 0 ? $"{_processMemoryBytes / 1048576.0:F0} MB" : "--";
    private static string Percent(double? value) => value.HasValue ? $"{value:F0}%" : UsageAvailable ? "--" : "N/A";

    private static string CompactUsageLine() =>
        $" {Slate}CPU {Plain}{Percent(_cpuPercent)}   {Slate}内存 {Plain}{Percent(MemoryPercent)}   {Slate}进程 {Plain}{ProcessMemory}{Reset}";

    private static List<string> BuildRightLines(int width)
    {
        string Stat(string label, string value) => Pair(width, $" {Slate}{label}{Reset}", $"{Plain}{value}{Reset} ");
        string Meter(double? percent) => " " + BuildBar((percent ?? 0) / 100, width - 2, percent >= 90 ? Amber : Green);
        int black = _loadingCompleted ? _infoBlackCount : _loadBlackDone;
        int white = _loadingCompleted ? _infoWhiteCount : _loadWhiteDone;
        string memory = _memoryTotalBytes > 0
            ? $"{_memoryUsedBytes / 1073741824.0:F1}/{_memoryTotalBytes / 1073741824.0:F1} GB  {Percent(MemoryPercent)}"
            : Percent(null);
        return
        [
            Section(width, "训练会话"),
            Stat("开始时间", _headerStarted),
            Stat(_loadingCompleted ? "样本总数" : "已载入", $"{black + white:N0}"),
            Stat("黑样本", $"{Accent}{black:N0}"),
            Stat("白样本", $"{Green}{white:N0}"),
            "",
            Section(width, "系统占用"),
            Stat("CPU", Percent(_cpuPercent)),
            Meter(_cpuPercent),
            "",
            Stat("内存", memory),
            Meter(MemoryPercent),
            Stat("本进程", ProcessMemory)
        ];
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
        return $"{color}{new string('━', filled)}{Rule}{new string('─', width - filled)}{Reset}";
    }

    private static string ProgressLine(string label, int done, int total, int width, string color)
    {
        double ratio = total > 0 ? (double)done / total : 0;
        string counts = total < 0 ? "等待扫描" : total == 0 ? "无文件" : $"{done}/{total}  {ratio * 100,3:F0}%";
        int fieldWidth = Math.Max(19, VisibleLength(counts));
        int barWidth = Math.Clamp(width - VisibleLength(label) - fieldWidth - 4, 1, RuleWidth);
        string bar = BuildBar(ratio, barWidth, color);
        return $" {Soft}{label}  {bar} {new string(' ', fieldWidth - VisibleLength(counts))}{Plain}{counts}{Reset}";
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
        return " " + string.Join($"  {Slate}›{Reset}  ", chips);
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
        int tailBudget = keepHead ? maxWidth - prefixWidth - 2 : maxWidth - 1;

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
