using Xdows_Model_Maker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>训练界面（TrainingUi）回归测试：输出截获状态机、ANSI 处理与日志归档。</summary>
internal static class TrainingUiArchitectureTests
{
    public static void Run()
    {
        AssertThemedWriterLineHandling();
        AssertStreamingOutputHasNoAnsi();
        AssertAnsiHelpers();
        AssertLogLineTruncation();
        AssertPredictionFormatting();
        AssertZeroFailureIsNotError();
        AssertLogFileStripsAnsi();
        AssertSessionWritesLogFile();
        Console.WriteLine("PASS: 训练界面不再丢弃以 CRLF 结尾的日志行，流式输出不含 ANSI 序列，会话日志可归档。");
    }

    private static void AssertLogLineTruncation()
    {
        const string green = "\x1b[38;2;52;211;153m";
        const string reset = "\x1b[0m";
        const string path = @"D:\Code\Xdows-Model\Xdows-Model-Maker\bin\x64\Debug\net11.0-windows10.0.26100.0\Xdows-Model-Flash.zip";

        // 路径超宽：保留行首说明和路径尾部（文件名），并沿用原来的颜色。
        string clipped = TrainingUi.TruncateLogLine($"{green}  ✓ ML.NET 模型已保存至: {path}{reset}", 64);
        string plain = TrainingUi.StripAnsi(clipped);
        if (TrainingUi.VisibleLength(clipped) > 64)
            throw new InvalidOperationException($"路径日志截断后仍有 {TrainingUi.VisibleLength(clipped)} 列。");
        if (!plain.EndsWith(@"\Xdows-Model-Flash.zip") || !plain.Contains("ML.NET 模型已保存至: ") || !plain.Contains("…"))
            throw new InvalidOperationException($"路径日志截断后应保留行首说明与文件名：{plain}。");
        if (!clipped.Contains(green))
            throw new InvalidOperationException($"路径日志截断后丢失了原有颜色：{Escaped(clipped)}。");

        // 行首说明长到路径尾部放不下：丢掉说明，只留路径尾部。
        string longHead = "这是一段非常非常长的说明文字用于占满整行宽度以至于路径尾部没有空间了";
        plain = TrainingUi.StripAnsi(TrainingUi.TruncateLogLine($"{green}{longHead}: {path}{reset}", 64));
        if (!plain.StartsWith("…") || plain.Contains("说明文字") || !plain.EndsWith(@"\Xdows-Model-Flash.zip"))
            throw new InvalidOperationException($"行首过长时应只保留路径尾部：{plain}。");

        string logHint = TrainingUi.TruncateLogLine("训练日志已保存至: …\\training-logs\\training-20261220-070000.log", 48);
        string logHintPlain = TrainingUi.StripAnsi(logHint);
        if (TrainingUi.VisibleLength(logHint) > 48 || !logHintPlain.EndsWith("training-20261220-070000.log") ||
            !logHintPlain.StartsWith("训练日志已保存至:"))
            throw new InvalidOperationException($"长日志路径应优先保留说明和文件名：{logHintPlain}。");

        // 非路径行保持从头截断；未超宽的行原样返回。
        string text = new('a', 100);
        if (TrainingUi.StripAnsi(TrainingUi.TruncateLogLine(text, 10)) != "aaaaaaaaaa")
            throw new InvalidOperationException("非路径日志行应保持从头截断。");
        if (TrainingUi.TruncateLogLine("short", 10) != "short")
            throw new InvalidOperationException("未超宽的日志行应原样返回。");
        string folder = "样本目录: C:\\" + new string('b', 60);
        if (!TrainingUi.StripAnsi(TrainingUi.TruncateLogLine(folder, 20)).StartsWith("样本目录: C:\\bbb"))
            throw new InvalidOperationException("没有扩展名的目录路径不属于文件路径，应保持从头截断。");
    }

    private static void AssertPredictionFormatting()
    {
        string hashName = new string('A', 64);
        string prediction = ModelTrainer.FormatPredictionForTest(
            Path.Combine(@"D:\samples", hashName), isMaliciousSample: true, predictedMalicious: true,
            probability: 0.98765f, score: 2.5f, threshold: 95);
        if (!prediction.StartsWith("黑 AAAAAAAA…AAAAAAAA", StringComparison.Ordinal) || prediction.Length > 100)
            throw new InvalidOperationException($"预测输出没有将 SHA-256 文件名缩成头尾：{prediction}");
        string longFileName = ModelTrainer.FormatPredictionForTest(
            Path.Combine(@"D:\samples", new string('x', 100) + ".exe"), isMaliciousSample: false,
            predictedMalicious: false, probability: 0.0123f, score: -1.5f, threshold: 95);
        if (longFileName.Length > 100 || !longFileName.Contains("…", StringComparison.Ordinal) ||
            !longFileName.EndsWith(".exe→白 1.23%", StringComparison.Ordinal))
            throw new InvalidOperationException($"超长预测文件名没有缩略显示：{longFileName}");

        string first = "黑 AAAAAAAA…AAAAAAAA→黑 98.77%";
        string second = "白 sample.exe→白 1.23%";
        string paired = TrainingUi.TruncateLogLine($"{first}  |  {second}", 80);
        if (!paired.Contains("sample.exe", StringComparison.Ordinal))
            throw new InvalidOperationException($"双样本预测行过宽时应优先显示行尾第二个文件名：{paired}");
        string paddedPair = TrainingUi.TruncateLogLine($"{first}  |  {second}", 140);
        if (!paddedPair.StartsWith(first, StringComparison.Ordinal) || !paddedPair.EndsWith(second, StringComparison.Ordinal))
            throw new InvalidOperationException("双样本预测行未在同一行保留两条预测结果。");
    }

    private static void AssertZeroFailureIsNotError()
    {
        const string red = "\x1b[38;2;248;113;113m";
        if (TrainingUi.StyleOutputLine("提取完成：成功 10 个，失败 0 个").Contains(red))
            throw new InvalidOperationException("“失败 0 个”是成功结果，不应按错误着色。");
        if (!TrainingUi.StyleOutputLine("提取完成：成功 8 个，失败 2 个").Contains(red))
            throw new InvalidOperationException("“失败 2 个”应按错误着色。");
    }

    private static void AssertThemedWriterLineHandling()
    {
        // Windows 上 Console.WriteLine("x") 送来的是 x + CR + LF：必须恰好落成一行日志。
        (List<string> logged, string stream) = Capture(writer => writer.Write("text\r\n"));
        AssertLines(logged, new[] { "text" }, "CRLF 结尾的日志行没有进入日志区");
        AssertLines(SplitLines(stream), new[] { "text" }, "CRLF 结尾的日志行没有写入流式输出");

        (logged, stream) = Capture(writer =>
        {
            foreach (char c in "text\r\n")
                writer.Write(c);
        });
        AssertLines(logged, new[] { "text" }, "逐字符写入的 CRLF 日志行没有进入日志区");

        (logged, stream) = Capture(writer => writer.Write("text\n"));
        AssertLines(logged, new[] { "text" }, "LF 结尾的日志行没有进入日志区");
        AssertLines(SplitLines(stream), new[] { "text" }, "LF 结尾的日志行没有写入流式输出");

        (logged, _) = Capture(writer => writer.WriteLine("x"));
        AssertLines(logged, new[] { "x" }, "Console.WriteLine 的日志行没有进入日志区");

        (logged, stream) = Capture(writer => writer.Write("line1\nline2\r\n"));
        AssertLines(logged, new[] { "line1", "line2" }, "连续多行日志的行数或顺序错误");

        // 空行（单独的 LF）保持原样，作为日志段落间隔。
        (logged, _) = Capture(writer => writer.Write("a\n\nb\n"));
        AssertLines(logged, new[] { "a", "", "b" }, "单独 LF 的空日志行没有保留");

        // 真实进度流：\r 分隔的进度只刷新状态行，结束时 \r\n 不得落成日志行。
        (logged, stream) = Capture(writer => writer.Write("\r50%\r75%\r100%\r\n"));
        AssertLines(logged, Array.Empty<string>(), "进度流被当作普通日志行记录");
        AssertLines(SplitLines(stream), new[] { "50%", "75%", "100%" }, "进度值没有按顺序写入流式输出");

        (logged, stream) = Capture(writer =>
        {
            writer.Write("\r50%");
            writer.Write("\r75%");
            writer.Write("\r100%");
            writer.Write("\r\n");
        });
        AssertLines(logged, Array.Empty<string>(), "分次写入的进度流被当作普通日志行记录");
        AssertLines(SplitLines(stream), new[] { "50%", "75%", "100%" }, "分次写入的进度值没有按顺序刷新");

        // 进度文本后面直接跟 WriteLine 的正文（中间没有换行）：正文不能丢。
        (logged, _) = Capture(writer =>
        {
            writer.Write("\r已加载 (2/2)");
            writer.Write("加载完成\n");
        });
        if (logged.Count != 1 || !logged[0].Contains("加载完成"))
            throw new InvalidOperationException($"进度行后紧跟的正文丢失：实际 [{string.Join(" | ", logged)}]。");
    }

    private static void AssertStreamingOutputHasNoAnsi()
    {
        // 流式输出（重定向/小窗口）必须始终是纯文本：日志行、进度行、半行都不带 ANSI 序列。
        (List<string> logged, string stream) = Capture(writer =>
        {
            writer.Write("\x1b[31mred\x1b[0m line\r\n");
            writer.Write("\r\x1b[32m50%\x1b[0m\r\n");
            writer.Write("\x1b[1mpartial\x1b[0m");
            writer.Flush();
        });
        if (stream.Contains('\x1b') || logged.Any(line => line.Contains('\x1b')))
            throw new InvalidOperationException($"流式输出包含 ANSI 序列：{Escaped(stream)}");
        AssertLines(SplitLines(stream), new[] { "red line", "50%", "partial" }, "流式输出的行内容错误");
        AssertLines(logged, new[] { "red line" }, "流式模式下只有普通日志行进入日志区");
    }

    private static void AssertAnsiHelpers()
    {
        const string styled = "\x1b[38;2;52;211;153m✓ 已保存至\x1b[0m";
        if (TrainingUi.StripAnsi(styled) != "✓ 已保存至")
            throw new InvalidOperationException($"StripAnsi 结果错误：{Escaped(TrainingUi.StripAnsi(styled))}。");
        if (!ReferenceEquals(TrainingUi.StripAnsi("plain"), "plain"))
            throw new InvalidOperationException("StripAnsi 对不含 ANSI 的文本应原样返回。");

        // ✓ 按 1 列、空格 1 列、CJK 每字 2 列计算；颜色序列不计宽度。
        if (TrainingUi.VisibleLength(styled) != 10)
            throw new InvalidOperationException($"VisibleLength 结果错误：{TrainingUi.VisibleLength(styled)}。");

        if (TrainingUi.VisibleLength(TrainingUi.TruncateAnsi("中文字", 3)) > 3 ||
            TrainingUi.StripAnsi(TrainingUi.TruncateAnsi("中文字", 3)) != "中")
            throw new InvalidOperationException("TruncateAnsi 没有在宽字符边界上截断。");
        if (TrainingUi.TruncateAnsi("中文", 4) != "中文")
            throw new InvalidOperationException("TruncateAnsi 对未超宽的文本应原样返回。");
        string clipped = TrainingUi.TruncateAnsi(styled, 5);
        if (TrainingUi.VisibleLength(clipped) > 5 || TrainingUi.StripAnsi(clipped) != "✓ 已")
            throw new InvalidOperationException($"TruncateAnsi 带颜色截断结果错误：{Escaped(clipped)}。");

        if (TrainingUi.PadAnsi("中", 4) != "中  ")
            throw new InvalidOperationException("PadAnsi 没有按显示宽度补空格。");
        if (TrainingUi.PadAnsi(styled, 12) != styled + "  ")
            throw new InvalidOperationException("PadAnsi 对带颜色的文本没有按显示宽度补空格。");
        if (TrainingUi.VisibleLength(TrainingUi.PadAnsi("中文中文", 5)) != 5)
            throw new InvalidOperationException("PadAnsi 截断加补齐后的显示宽度不等于目标宽度。");
    }

    private static void AssertLogFileStripsAnsi()
    {
        string directory = Path.Combine(Path.GetTempPath(), $"xdows-training-ui-{Guid.NewGuid():N}");
        try
        {
            TrainingUi.LogLines.Clear();
            var writer = new TrainingUi.ThemedWriter(new StringWriter());
            writer.Write("\x1b[31mred\x1b[0m line\r\n");
            writer.Write("\r\x1b[32m50%\x1b[0m\r\n");
            TrainingUi.Success("模型已保存");

            string? path = TrainingUi.WriteLogFile(directory);
            if (path == null || !File.Exists(path))
                throw new InvalidOperationException("EndSession 应把会话日志写入 training-yyyyMMdd-HHmmss.log。");
            if (!Path.GetFileName(path).StartsWith("training-") || Path.GetExtension(path) != ".log")
                throw new InvalidOperationException($"日志文件名不符合约定：{Path.GetFileName(path)}。");
            string content = File.ReadAllText(path);
            if (content.Contains('\x1b'))
                throw new InvalidOperationException("日志文件里残留了 ANSI 颜色序列。");
            // 进度不进日志；界面自身的消息保留缩进与符号。
            AssertLines(SplitLines(content), new[] { "red line", "  ✓ 模型已保存" }, "日志文件内容错误");

            // 归档目录被同名文件占住时必须静默失败，不能把异常抛进训练流程。
            string blocker = Path.Combine(directory, "blocker");
            File.WriteAllText(blocker, string.Empty);
            if (TrainingUi.WriteLogFile(blocker) != null)
                throw new InvalidOperationException("日志目录不可写时 WriteLogFile 应返回 null。");
        }
        finally
        {
            try
            {
                Directory.Delete(directory, recursive: true);
            }
            catch (IOException)
            {
                // 临时目录清理失败不影响断言结论。
            }
        }
    }

    private static void AssertSessionWritesLogFile()
    {
        // 开会话会清屏并接管控制台，只能在输出被重定向（流式模式）时做端到端验证。
        if (!Console.IsOutputRedirected)
        {
            Console.WriteLine("  INFO 输出未被重定向，跳过 TrainingUi 会话端到端日志归档检查。");
            return;
        }

        string logDirectory = Path.Combine(AppContext.BaseDirectory, "training-logs");
        var before = Directory.Exists(logDirectory)
            ? Directory.GetFiles(logDirectory).ToHashSet(StringComparer.OrdinalIgnoreCase)
            : new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        TextWriter originalOut = Console.Out;
        TextWriter originalError = Console.Error;
        TrainingUi.BeginSession();
        TrainingUi.Success("模型已保存");
        Console.WriteLine("来自训练器的输出");
        Console.Error.WriteLine("来自 stderr 的输出");
        TrainingUi.Summary(
            new[] { new TrainingModelOutcome("Flash", true, TimeSpan.FromSeconds(1), "model.zip", "model.onnx") },
            TimeSpan.FromSeconds(2),
            10);
        TrainingUi.EndSession();
        TrainingUi.EndSession();

        if (!ReferenceEquals(Console.Out, originalOut) || !ReferenceEquals(Console.Error, originalError))
            throw new InvalidOperationException("EndSession 没有把 Console.Out / Console.Error 恢复成会话前的写入器。");
        if (TrainingUi.IsSessionActive)
            throw new InvalidOperationException("EndSession 之后会话仍处于活动状态。");

        string[] created = Directory.GetFiles(logDirectory)
            .Where(path => !before.Contains(path))
            .ToArray();
        try
        {
            if (created.Length != 1)
                throw new InvalidOperationException($"EndSession 应生成 1 个日志文件，实际 {created.Length} 个。");
            string content = File.ReadAllText(created[0]);
            if (content.Contains('\x1b'))
                throw new InvalidOperationException("会话日志文件里残留了 ANSI 颜色序列。");
            // 摘要是 EndSession 之前最后写入的日志，必须出现在归档里。
            foreach (string expected in new[] { "模型已保存", "来自训练器的输出", "来自 stderr 的输出", "训练摘要", "Flash" })
            {
                if (!content.Contains(expected))
                    throw new InvalidOperationException($"会话日志缺少“{expected}”：{content.Replace("\r", "").Replace("\n", " | ")}");
            }
        }
        finally
        {
            foreach (string path in created)
                File.Delete(path);
        }
    }

    /// <summary>用可捕获的输出目标驱动 ThemedWriter（未开会话即为流式模式），返回落下的日志行与流式原文。</summary>
    private static (List<string> Logged, string Stream) Capture(Action<TextWriter> write)
    {
        var output = new StringWriter();
        TrainingUi.LogLines.Clear();
        write(new TrainingUi.ThemedWriter(output));
        return (TrainingUi.LogLines.Select(TrainingUi.StripAnsi).ToList(), output.ToString());
    }

    private static List<string> SplitLines(string stream)
    {
        List<string> lines = stream.Split('\n').Select(line => line.TrimEnd('\r')).ToList();
        if (lines.Count > 0 && lines[^1].Length == 0)
            lines.RemoveAt(lines.Count - 1);
        return lines;
    }

    private static void AssertLines(List<string> actual, string[] expected, string scenario)
    {
        if (!actual.SequenceEqual(expected))
            throw new InvalidOperationException(
                $"{scenario}：期望 [{string.Join(" | ", expected)}]，实际 [{string.Join(" | ", actual)}]。");
    }

    private static string Escaped(string text) => text.Replace("\x1b", "\\x1b").Replace("\r", "\\r").Replace("\n", "\\n");
}
