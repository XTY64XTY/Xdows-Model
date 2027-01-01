using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Caller;

internal static class Program
{
#if ADAPTIVE_DEFAULT
    private const ModelMode DefaultMode = ModelMode.Adaptive;
#else
    private const ModelMode DefaultMode = ModelMode.Flash;
#endif
    private sealed record CallerOptions(
        ModelMode Mode,
        string? ModelPath,
        bool UseFixedThreshold,
        bool EngineProtocol);

    private interface IScanEngine : IDisposable
    {
        ModelMode Mode { get; }

        void Initialize();

        ScanResult Scan(string filePath);
    }

    private readonly record struct ScanResult(ScanVerdict Verdict, float Probability);

    private static string VerdictName(ScanVerdict verdict) => verdict switch
    {
        ScanVerdict.Malware => "Malware",
        ScanVerdict.Suspicious => "Suspicious",
        _ => "Clean"
    };

    private static void Main(string[] args)
    {
        bool engineProtocol = args.Any(IsEngineArgument) ||
            (IsEngineHost() && !args.Any(IsHelpArgument));

        if (args.Any(IsHelpArgument))
        {
            PrintBanner();
            PrintUsage();
            return;
        }

        if (engineProtocol)
        {
            RunEngineProtocol(args);
            return;
        }

        PrintBanner();

        if (!TryParseOptions(args, out CallerOptions options, out string? error))
        {
            Environment.ExitCode = 1;
            Console.WriteLine($"参数错误：{error}");
            Console.WriteLine();
            PrintUsage();
            return;
        }

        try
        {
            ModelInvoker.AutoThresholdSelection = !options.UseFixedThreshold;
            using IScanEngine engine = CreateEngine(options);
            Console.WriteLine($"正在初始化 {engine.Mode} 模型...");
            engine.Initialize();
            Console.WriteLine($"{engine.Mode} 模型初始化完成。");
            PrintActiveThreshold(engine.Mode);
            Console.WriteLine();

            RunInputLoop(engine);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"模型返回：Error(初始化模型过程中发生错误：{ToSingleLine(ex.Message)})");
        }
    }

    private static void RunEngineProtocol(string[] args)
    {
        // 规范 3.1：引擎进程不得向 stderr 写诊断输出，stdout 只允许 NDJSON。
        // 底层可能直接写 Console.Error（如阈值清单被忽略），统一在此屏蔽，失败改用错误帧上报。
        Console.SetError(TextWriter.Null);

        if (!TryParseOptions(args, out CallerOptions options, out string? error))
        {
            WriteFrame(BrewTotalEngineProtocol.CreateErrorResponse(
                "ERR_INITIALIZATION", $"Invalid arguments: {error}"));
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            ModelInvoker.AutoThresholdSelection = !options.UseFixedThreshold;
            using IScanEngine engine = CreateEngine(options);
            engine.Initialize();

            // 静默写入时先用它确认底层没碰 stdout，再启动协议。
            var protocol = new BrewTotalEngineProtocol(path =>
            {
                ScanResult result = engine.Scan(path);
                return (result.Verdict, result.Probability);
            });

            WriteFrame(protocol.CreateReadyResponse());

            string? requestLine;
            while ((requestLine = Console.In.ReadLine()) != null)
            {
                if (string.IsNullOrWhiteSpace(requestLine))
                    continue;

                bool exit = protocol.HandleRequest(requestLine, out string responseJson);
                WriteFrame(responseJson);
                if (exit)
                    return;
            }
        }
        catch (Exception ex)
        {
            WriteFrame(BrewTotalEngineProtocol.CreateErrorResponse(
                "ERR_INITIALIZATION", $"Engine initialization failed: {ToSingleLine(ex.Message)}"));
            Environment.ExitCode = 1;
        }
    }

    private static void WriteFrame(string json)
    {
        Console.Out.WriteLine(json);
        Console.Out.Flush();
    }

    private static bool IsEngineArgument(string argument) =>
        argument.Equals("--engine", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// BrewTotal 平台按规范直接启动引擎进程、不带任何参数，此时 stdin/stdout 都被重定向。
    /// 交互式控制台不会重定向这两个流，因此用它区分两种启动方式。
    /// </summary>
    private static bool IsEngineHost() =>
        Console.IsInputRedirected && Console.IsOutputRedirected;

    private static void PrintBanner()
    {
        Console.WriteLine("Xdows Model 调用器 By Shiyi");
        Console.WriteLine("输入 Help 以获取帮助");
        Console.WriteLine();
    }

    private static void RunInputLoop(IScanEngine engine)
    {
        while (true)
        {
            Console.Write("输入操作：");
            string? input = Console.ReadLine();
            if (input is null)
                return;

            string filePath = Unquote(input.Trim());
            if (IsHelpCommand(filePath))
            {
                Console.WriteLine();
                PrintUsage();
                Console.WriteLine();
                continue;
            }

            if (IsQuitCommand(filePath))
                return;
            Console.WriteLine($"扫描模式：{engine.Mode}");

            if (filePath.Length == 0)
            {
                Console.WriteLine("模型返回：Error(文件名没有被指定)\n");
                continue;
            }

            try
            {
                if (!File.Exists(filePath))
                {
                    Console.WriteLine($"模型返回：Error(找不到指定文件：{filePath})\n");
                    continue;
                }

                ScanResult result = engine.Scan(filePath);
                string verdict = VerdictName(result.Verdict);
                Console.WriteLine($"模型返回：{verdict}({result.Probability:F2}%)\n");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"模型返回：Error({ToSingleLine(ex.Message)})\n");
            }
        }
    }

    private static void PrintActiveThreshold(ModelMode mode)
    {
        if (mode == ModelMode.Adaptive)
        {
            Console.WriteLine(
                $"固定判毒阈值：Flash {ModelInvoker.GetThreshold(ModelMode.Flash):F2}% / " +
                $"Pro {ModelInvoker.GetThreshold(ModelMode.Pro):F2}%");
            foreach (ModelMode m in new[] { ModelMode.Flash, ModelMode.Pro })
            {
                Console.WriteLine(
                    $"推荐判毒阈值（{m}）：{ModelInvoker.GetRecommendedThreshold(m):F2}%");
            }
            return;
        }

        Console.WriteLine(
            $"固定判毒阈值：{ModelInvoker.GetThreshold(mode):F2}%");
        Console.WriteLine(
            $"推荐判毒阈值：{ModelInvoker.GetRecommendedThreshold(mode):F2}%");
    }

    private static IScanEngine CreateEngine(CallerOptions options) =>
        options.Mode switch
        {
            ModelMode.Flash => new SingleModelScanEngine(ModelMode.Flash, ModelInvoker.InitializeFlash, options.ModelPath),
            ModelMode.Pro => new SingleModelScanEngine(ModelMode.Pro, ModelInvoker.InitializePro, options.ModelPath),
            ModelMode.Adaptive => new AdaptiveScanEngine(options.ModelPath),
            _ => throw new ArgumentOutOfRangeException(nameof(options.Mode), options.Mode, "不支持的模型模式。")
        };

    private sealed class SingleModelScanEngine : IScanEngine
    {
        private readonly Action<string?> _initialize;
        private readonly string? _modelPath;
        private bool _initialized;

        public SingleModelScanEngine(ModelMode mode, Action<string?> initialize, string? modelPath)
        {
            Mode = mode;
            _initialize = initialize;
            _modelPath = modelPath;
        }

        public ModelMode Mode { get; }

        public void Initialize()
        {
            // 先落配置默认值，再加载模型：加载过程会用模型旁的阈值清单覆盖默认值。
            // 顺序颠倒会让固定阈值把清单推荐值覆盖掉。
            ModelInvoker.ConfigureThresholds(new TrainingConfig());
            _initialize(_modelPath);
            _initialized = true;
        }

        public ScanResult Scan(string filePath)
        {
            if (!_initialized)
                throw new InvalidOperationException($"{Mode} 模型尚未初始化。");

            var (verdict, probability) = ModelInvoker.ScanFile(filePath);
            return new ScanResult(verdict, probability);
        }

        public void Dispose()
        {
            if (_initialized)
                ModelInvoker.UnloadModel();
        }
    }

    private sealed class AdaptiveScanEngine : IScanEngine
    {
        private readonly string? _modelDirectory;
        private AdaptiveModelSession? _session;

        public AdaptiveScanEngine(string? modelPath)
        {
            _modelDirectory = ResolveModelDirectory(modelPath);
        }

        public ModelMode Mode => ModelMode.Adaptive;

        public void Initialize()
        {
            _session = ModelInvoker.CreateAdaptiveSession(_modelDirectory, new TrainingConfig());
        }

        public ScanResult Scan(string filePath)
        {
            AdaptiveModelSession session = _session ??
                throw new InvalidOperationException("Adaptive 模型尚未初始化。");
            AdaptiveScanResult result = session.ScanFile(filePath);
            return new ScanResult(result.Verdict, result.Probability);
        }

        public void Dispose() => _session?.Dispose();
    }

    private static string? ResolveModelDirectory(string? modelPath)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            return null;
        return Directory.Exists(modelPath) ? modelPath : Path.GetDirectoryName(modelPath);
    }

    private static bool TryParseOptions(
        string[] args,
        out CallerOptions options,
        out string? error)
    {
        ModelMode mode = DefaultMode;
        bool modeSpecified = false;
        string? modelPath = null;
        bool useFixedThreshold = false;
        bool engineProtocol = false;

        for (int index = 0; index < args.Length; index++)
        {
            string argument = args[index];
            if (TryParseMode(argument, out ModelMode parsedMode))
            {
                if (modeSpecified)
                {
                    options = null!;
                    error = "-f、-p 和 -a 只能指定一个。";
                    return false;
                }

                mode = parsedMode;
                modeSpecified = true;
                continue;
            }

            if (string.Equals(argument, "--fixed-threshold", StringComparison.OrdinalIgnoreCase))
            {
                useFixedThreshold = true;
                continue;
            }

            if (string.Equals(argument, "--engine", StringComparison.OrdinalIgnoreCase))
            {
                engineProtocol = true;
                continue;
            }

            if (string.Equals(argument, "--model", StringComparison.OrdinalIgnoreCase))
            {
                if (++index >= args.Length)
                {
                    options = null!;
                    error = "--model 后缺少模型路径。";
                    return false;
                }

                modelPath = Unquote(args[index]);
                continue;
            }

            options = null!;
            error = $"无法识别参数：{argument}";
            return false;
        }

        options = new CallerOptions(mode, modelPath, useFixedThreshold, engineProtocol);
        error = null;
        return true;
    }

    private static bool TryParseMode(string argument, out ModelMode mode)
    {
        mode = argument.ToLowerInvariant() switch
        {
            "-f" => ModelMode.Flash,
            "-p" => ModelMode.Pro,
            "-a" => ModelMode.Adaptive,
            _ => (ModelMode)(-1)
        };
        return Enum.IsDefined(mode);
    }

    private static bool IsHelpArgument(string argument) =>
        argument.Equals("-h", StringComparison.OrdinalIgnoreCase) ||
        argument.Equals("--help", StringComparison.OrdinalIgnoreCase) ||
        argument.Equals("/?", StringComparison.OrdinalIgnoreCase);

    private static bool IsHelpCommand(string input) =>
        input.Equals("Help", StringComparison.OrdinalIgnoreCase);

    private static bool IsQuitCommand(string input) =>
        input.Equals("Quit", StringComparison.OrdinalIgnoreCase);

    private static string Unquote(string value)
    {
        string trimmed = value.Trim();
        if (trimmed.Length >= 2 &&
            ((trimmed[0] == '"' && trimmed[^1] == '"') ||
             (trimmed[0] == '\'' && trimmed[^1] == '\'')))
        {
            return trimmed[1..^1];
        }

        return trimmed;
    }

    private static string ToSingleLine(string message) =>
        message.Replace('\r', ' ').Replace('\n', ' ');

    private static void PrintUsage()
    {
        Console.WriteLine("帮助菜单");
        Console.WriteLine();
        Console.WriteLine("用法：");
        Console.WriteLine("  Xdows-Model-Caller.exe [-f|-p|-a] [--model <模型路径>] [--engine]");
        Console.WriteLine();
        Console.WriteLine("推荐模式：");
        Console.WriteLine($"  默认模型：{DefaultMode}（含 BrewTotal 无参数启动）");
        Console.WriteLine("  -f                  Flash：轻量快速，偏低误报");
        Console.WriteLine("  -a                  Adaptive：分阶段查杀，检出与误报平衡");
        Console.WriteLine();
        Console.WriteLine("直接评测模式：");
        Console.WriteLine("  -p                  仅运行 Pro 模型");
        Console.WriteLine("  Adaptive 先运行 Flash，再按需复核；旧模型目录使用 Pro 复核。");
        Console.WriteLine();
        Console.WriteLine("其他选项：");
        Console.WriteLine("  --model <路径>      指定模型文件；Adaptive 模式可指定模型目录");
        Console.WriteLine("  --fixed-threshold   忽略模型旁的阈值清单，使用配置里的固定阈值");
        Console.WriteLine("  --engine            强制以 BrewTotal 常驻引擎模式运行；stdin 与 stdout 均被重定向时自动启用，无需该参数");
        Console.WriteLine("  -h, --help, /?      显示此帮助菜单");
        Console.WriteLine();
        Console.WriteLine("阈值说明：");
        Console.WriteLine("  默认自动采用模型旁 *.threshold.json 中训练阶段校准出的推荐阈值。");
        Console.WriteLine("  清单缺失或无效时回退到配置里的固定阈值，初始化后会打印实际生效的阈值。");
        Console.WriteLine();
        Console.WriteLine("判定说明（三档）：");
        Console.WriteLine("  输出 >= 固定阈值 → Malware；固定阈值 > 输出 >= 推荐阈值 → Suspicious；输出 < 推荐阈值 → Clean。");
        Console.WriteLine("  推荐阈值与固定阈值一致时无 Suspicious 区间，退化为二档判定。");
        Console.WriteLine();
        Console.WriteLine("交互说明：");
        Console.WriteLine("  模型初始化后可连续输入需要扫描的文件名。");
        Console.WriteLine("  带空格的文件名可以使用单引号或双引号包裹。");
        Console.WriteLine("  输入 Help 可显示此帮助菜单。");
        Console.WriteLine("  输入 Quit 可关闭调用器。");
        Console.WriteLine();
        Console.WriteLine("示例：");
        Console.WriteLine("  Xdows-Model-Caller.exe");
        Console.WriteLine("  Xdows-Model-Caller.exe -p");
        Console.WriteLine("  Xdows-Model-Caller.exe");
        Console.WriteLine("  Xdows-Model-Caller.exe -a --model \"D:\\Models\"");
        Console.WriteLine("  Xdows-Model-Caller.exe -a --engine");
    }
}
