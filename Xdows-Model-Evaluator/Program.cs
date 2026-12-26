using System.Diagnostics;
using System.Globalization;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Evaluator;

internal static class Program
{
    private static int Main(string[] args)
    {
        EvaluationOptions options;
        try
        {
            options = EvaluationOptions.Parse(args);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"参数错误：{ex.Message}");
            return 1;
        }
        if (options.ShowHelp)
        {
            PrintUsage();
            return 0;
        }

        if (options.Latency && options.Modes.Any(mode =>
                !mode.Equals("flash", StringComparison.OrdinalIgnoreCase) &&
                !mode.Equals("adaptive", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine("--latency 目前只支持 --mode flash 或 --mode adaptive");
            return 1;
        }
        if (options.Latency && options.Jobs > 1)
            Console.WriteLine("--latency 下按串行采样计时，忽略 --jobs。");

        var config = new TrainingConfig();
        string blackFolder = options.BlackFolder ?? config.BlackFolder;
        string whiteFolder = options.WhiteFolder ?? config.WhiteFolder;

        if (!Directory.Exists(blackFolder))
        {
            Console.WriteLine($"黑样本目录不存在: {blackFolder}");
            return 1;
        }
        if (!Directory.Exists(whiteFolder))
        {
            Console.WriteLine($"白样本目录不存在: {whiteFolder}");
            return 1;
        }

        List<string> blackFiles;
        List<string> whiteFiles;
        if (options.HoldoutListPath != null)
        {
            // --holdout：逐个评估清单里列出的文件（训练器导出的保留测试集），标签沿用黑/白目录约定，不再抽样。
            try
            {
                (blackFiles, whiteFiles) = LoadHoldout(options.HoldoutListPath, blackFolder, whiteFolder);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"读取保留测试集清单失败: {ex.Message}");
                return 1;
            }
            Console.WriteLine($"保留测试集清单: {options.HoldoutListPath}");
            if (options.LimitPerClass is > 0)
                Console.WriteLine("--holdout 下 --limit / --seed 不生效：按清单逐个评估。");
        }
        else
        {
            blackFiles = PickFiles(blackFolder, options.LimitPerClass, options.Seed);
            whiteFiles = PickFiles(whiteFolder, options.LimitPerClass, options.Seed + 1);
        }
        var samples = blackFiles.Select(path => new EvaluationSample(path, true))
            .Concat(whiteFiles.Select(path => new EvaluationSample(path, false)))
            .OrderBy(_ => StableRandom.Shared.Next())
            .ToList();

        Console.WriteLine($"黑样本: {blackFiles.Count}");
        Console.WriteLine($"白样本: {whiteFiles.Count}");
        Console.WriteLine($"总样本: {samples.Count}");
        Console.WriteLine();

        ModelInvoker.AutoThresholdSelection = !options.UseFixedThreshold;
        // 先落配置默认值；每个模式加载模型时会用模型旁的阈值清单覆盖它。
        ModelInvoker.ConfigureThresholds(config);

        using var csv = !string.IsNullOrWhiteSpace(options.CsvPath)
            ? new StreamWriter(options.CsvPath)
            : null;
        csv?.WriteLine("mode,path,label,prediction,probability,error");

        foreach (var mode in options.Modes)
        {
            // --latency：先扫描少量样本预热 JIT 与 ORT，预热样本不计入延迟统计。
            var latency = options.Latency
                ? new LatencyCollector(samples.Count, mode.Equals("adaptive", StringComparison.OrdinalIgnoreCase))
                : null;
            ModelInvoker.ScanPhaseObserver = latency != null && !latency.Adaptive
                ? new Action<TimeSpan, TimeSpan>(latency.Observe)
                : null;
            ModelInvoker.AdaptiveScanPhaseObserver = latency != null && latency.Adaptive
                ? new Action<AdaptiveScanPhases>(latency.ObserveAdaptive)
                : null;
            try
            {
                var result = EvaluateMode(mode, samples, options, csv, latency);
                PrintResult(result, config.FalsePositiveCostRatio);
                if (latency != null)
                    PrintLatency(latency);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"=== {mode} ===");
                Console.WriteLine($"评估失败: {ex.Message}");
            }
            finally
            {
                ModelInvoker.ScanPhaseObserver = null;
                ModelInvoker.AdaptiveScanPhaseObserver = null;
            }
            Console.WriteLine();
        }

        ModelInvoker.UnloadModel();
        return 0;
    }

    private static EvaluationResult EvaluateMode(string mode, List<EvaluationSample> samples, EvaluationOptions options, StreamWriter? csv, LatencyCollector? latency)
    {
        ModelInvoker.UnloadModel();
        InitializeMode(mode, options);

        long truePositive = 0;
        long falseNegative = 0;
        long falsePositive = 0;
        long trueNegative = 0;
        long failed = 0;

        // 每个样本的结果按原下标存放，最后按原顺序汇总：并行与串行的指标、CSV 顺序完全一致。
        var outcomes = new ScanOutcome[samples.Count];
        int jobs = latency != null ? 1 : Math.Max(1, options.Jobs);

        var stopwatch = Stopwatch.StartNew();
        if (jobs <= 1)
        {
            for (int i = 0; i < samples.Count; i++)
                outcomes[i] = ScanOne(samples[i], latency);
        }
        else
        {
            Parallel.For(0, samples.Count, new ParallelOptions { MaxDegreeOfParallelism = jobs },
                i => outcomes[i] = ScanOne(samples[i], latency: null));
        }
        stopwatch.Stop();

        var scores = new List<EvaluationScore>(samples.Count);
        for (int i = 0; i < samples.Count; i++)
        {
            EvaluationSample sample = samples[i];
            ScanOutcome outcome = outcomes[i];
            if (!outcome.Succeeded)
            {
                failed++;
                WriteCsv(csv, mode, sample.Path, sample.IsMalicious, null, null, outcome.Error);
                continue;
            }

            bool isVirus = outcome.IsVirus;
            scores.Add(new EvaluationScore(sample.IsMalicious, outcome.Probability));

            if (sample.IsMalicious && isVirus)
                truePositive++;
            else if (sample.IsMalicious)
                falseNegative++;
            else if (isVirus)
                falsePositive++;
            else
                trueNegative++;

            if (options.CsvAll || (sample.IsMalicious && !isVirus) || (!sample.IsMalicious && isVirus))
                WriteCsv(csv, mode, sample.Path, sample.IsMalicious, isVirus, outcome.Probability, "");
        }

        return EvaluationResult.Create(
            mode,
            truePositive,
            falseNegative,
            falsePositive,
            trueNegative,
            failed,
            stopwatch.Elapsed,
            scores);
    }

    private static ScanOutcome ScanOne(EvaluationSample sample, LatencyCollector? latency)
    {
        try
        {
            latency?.Begin(sample.Path);

            var (verdict, probability) = ModelInvoker.ScanFile(sample.Path);
            bool isVirus = verdict != ScanVerdict.Clean; // Suspicious 视为检出（positive）
            return new ScanOutcome(true, isVirus, probability, "");
        }
        catch (Exception ex)
        {
            return new ScanOutcome(false, false, 0, ex.Message);
        }
    }

    private static void InitializeMode(string mode, EvaluationOptions options)
    {
        switch (mode)
        {
            case "flash":
                ModelInvoker.InitializeFlash(options.FlashModelPath);
                break;
            case "pro":
                ModelInvoker.InitializePro(options.ProModelPath);
                break;
            case "adaptive":
                ModelInvoker.InitializeAdaptive(options.AdaptiveModelDirectory);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mode), $"未知模式: {mode}");
        }
    }

    private static List<string> PickFiles(string folder, int? limit, int seed)
    {
        var files = Directory.EnumerateFiles(folder)
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (limit is null || limit <= 0 || limit >= files.Count)
            return files;

        var random = new Random(seed);
        return files
            .OrderBy(_ => random.Next())
            .Take(limit.Value)
            .ToList();
    }

    /// <summary>
    /// 读取保留测试集清单（每行一个文件路径，空行忽略），按文件位于黑/白样本目录决定标签。
    /// 既不在黑目录也不在白目录下的路径说明清单与当前目录配置不一致：直接报错，不猜标签。
    /// </summary>
    private static (List<string> Black, List<string> White) LoadHoldout(
        string listPath,
        string blackFolder,
        string whiteFolder)
    {
        if (!File.Exists(listPath))
            throw new FileNotFoundException($"保留测试集清单不存在: {listPath}");

        string blackRoot = Path.GetFullPath(blackFolder)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string whiteRoot = Path.GetFullPath(whiteFolder)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;

        var black = new List<string>();
        var white = new List<string>();
        foreach (string line in File.ReadLines(listPath))
        {
            string path = line.Trim();
            if (path.Length == 0)
                continue;

            string fullPath = Path.GetFullPath(path);
            if (fullPath.StartsWith(blackRoot, StringComparison.OrdinalIgnoreCase))
                black.Add(fullPath);
            else if (fullPath.StartsWith(whiteRoot, StringComparison.OrdinalIgnoreCase))
                white.Add(fullPath);
            else
                throw new InvalidOperationException($"清单中的文件不在黑/白样本目录下，无法确定标签: {path}");
        }

        return (black, white);
    }

    private static void PrintResult(EvaluationResult result, double falsePositiveCostRatio)
    {
        Console.WriteLine($"=== {result.Mode} ===");
        Console.WriteLine($"N: {result.Total}, failed: {result.Failed}");
        Console.WriteLine($"TP: {result.TruePositive}, FN: {result.FalseNegative}");
        Console.WriteLine($"FP: {result.FalsePositive}, TN: {result.TrueNegative}");
        Console.WriteLine($"Accuracy: {result.Accuracy:P4}");
        Console.WriteLine($"TPR: {result.TruePositiveRate:P4}");
        Console.WriteLine($"FPR: {result.FalsePositiveRate:P4}");
        Console.WriteLine($"F1: {result.F1Score:P4}");
        if (result.Auc.HasValue)
            Console.WriteLine($"AUC: {result.Auc.Value:P4}");
        if (result.Auprc.HasValue)
            Console.WriteLine($"AUPRC: {result.Auprc.Value:P4}");
        Console.WriteLine($"Raw score: {result.RawScore:F2}");
        Console.WriteLine($"Weighted cost (1 FP = {falsePositiveCostRatio} FN): {result.WeightedCost(falsePositiveCostRatio):F1}");
        Console.WriteLine($"Avg scan time: {result.AverageScanTime.TotalMilliseconds:F3} ms");
    }

    // --latency：按文件大小分桶输出每样本两阶段耗时的百分位（nearest-rank）。
    private static void PrintLatency(LatencyCollector latency)
    {
        Console.WriteLine($"Latency (ms, per-sample, nearest-rank percentiles, {latency.WarmUp} warm-up samples excluded):");
        for (int bucket = 0; bucket <= LatencyCollector.BucketNames.Length; bucket++)
        {
            List<LatencySample> samples = latency.SamplesIn(bucket);
            string name = bucket < LatencyCollector.BucketNames.Length ? LatencyCollector.BucketNames[bucket] : "all";
            if (samples.Count == 0)
            {
                Console.WriteLine($"  {name,-12} n=    0");
                continue;
            }

            if (latency.Adaptive)
            {
                PrintLatencyPhase(name, samples.Count, "flash", samples.Select(s => s.FlashStageMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "escread", samples.Select(s => s.EscalationReadMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "pro-ext", samples.Select(s => s.ProExtractionMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "pro-inf", samples.Select(s => s.ProInferenceMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "total", samples.Select(s => s.TotalMs).ToArray());
            }
            else
            {
                PrintLatencyPhase(name, samples.Count, "extract", samples.Select(s => s.ExtractionMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "infer", samples.Select(s => s.InferenceMs).ToArray());
                PrintLatencyPhase(name, samples.Count, "total", samples.Select(s => s.TotalMs).ToArray());
            }
        }
    }

    private static void PrintLatencyPhase(string bucket, int count, string phase, double[] values)
    {
        Array.Sort(values);
        double mean = values.Average();
        Console.WriteLine(
            $"  {bucket,-12} n={count,5}  {phase,-7} p50={Percentile(values, 50),9:F3} p90={Percentile(values, 90),9:F3} " +
            $"p95={Percentile(values, 95),9:F3} p99={Percentile(values, 99),9:F3} avg={mean,9:F3} sum={values.Sum() / 1000,8:F2}s");
    }

    private static double Percentile(double[] sortedValues, int percentile)
    {
        int rank = (int)Math.Ceiling(percentile / 100.0 * sortedValues.Length) - 1;
        return sortedValues[Math.Clamp(rank, 0, sortedValues.Length - 1)];
    }

    private static void WriteCsv(StreamWriter? writer, string mode, string path, bool label, bool? prediction, float? probability, string error)
    {
        if (writer == null)
            return;

        writer.WriteLine(string.Join(',',
            Escape(mode),
            Escape(path),
            label ? "malicious" : "clean",
            prediction.HasValue ? (prediction.Value ? "malicious" : "clean") : "",
            probability.HasValue ? probability.Value.ToString("F4", CultureInfo.InvariantCulture) : "",
            Escape(error)));
    }

    private static string Escape(string value)
    {
        if (!value.Contains(',') && !value.Contains('"') && !value.Contains('\n') && !value.Contains('\r'))
            return value;

        return $"\"{value.Replace("\"", "\"\"")}\"";
    }

    private static void PrintUsage()
    {
        Console.WriteLine("用法:");
        Console.WriteLine("  Xdows-Model-Evaluator --mode all --limit 700 --csv hard-cases.csv");
        Console.WriteLine();
        Console.WriteLine("选项:");
        Console.WriteLine("  --mode <all|flash|pro|adaptive>    默认 all");
        Console.WriteLine("  --black <folder>                  黑样本目录，默认 TrainingConfig.BlackFolder");
        Console.WriteLine("  --white <folder>                  白样本目录，默认 TrainingConfig.WhiteFolder");
        Console.WriteLine("  --limit <n>                       每类抽样数量，默认全量");
        Console.WriteLine("  --seed <n>                        抽样种子，默认 42");
        Console.WriteLine("  --holdout <list file>             评估清单中列出的文件（训练器导出的 *.holdout.txt），代替抽样；--limit/--seed 不生效");
        Console.WriteLine("  --csv <path>                      只导出 FP/FN/失败样本");
        Console.WriteLine("  --csv-all                         与 --csv 搭配：导出全部样本的逐文件概率");
        Console.WriteLine("  --latency                         输出每样本延迟百分位（按文件大小分桶）；支持 --mode flash（提取/推理两阶段）与 --mode adaptive（Flash/升级续读/Pro 提取/推理四阶段）");
        Console.WriteLine("  --jobs <n>                        评估并行线程数，默认 1；--latency 下强制串行");
        Console.WriteLine("  --flash-model <path>              Flash ONNX 路径");
        Console.WriteLine("  --pro-model <path>                Pro ONNX 路径");
        Console.WriteLine("  --adaptive-model <dir>            Adaptive 模型目录（内含 Flash/Pro 模型）");
        Console.WriteLine("  --fixed-threshold                 忽略模型旁阈值清单，使用配置固定阈值");
    }
}

internal sealed record EvaluationSample(string Path, bool IsMalicious);

internal readonly record struct ScanOutcome(bool Succeeded, bool IsVirus, float Probability, string Error);

internal sealed record EvaluationScore(bool IsMalicious, float Probability);

internal sealed record EvaluationResult(
    string Mode,
    long TruePositive,
    long FalseNegative,
    long FalsePositive,
    long TrueNegative,
    long Failed,
    TimeSpan Elapsed,
    double? Auc,
    double? Auprc)
{
    public long Total => TruePositive + FalseNegative + FalsePositive + TrueNegative;
    public double Accuracy => Total > 0 ? (double)(TruePositive + TrueNegative) / Total : 0;
    public double Precision => TruePositive + FalsePositive > 0 ? (double)TruePositive / (TruePositive + FalsePositive) : 0;
    public double TruePositiveRate => TruePositive + FalseNegative > 0 ? (double)TruePositive / (TruePositive + FalseNegative) : 0;
    public double FalsePositiveRate => FalsePositive + TrueNegative > 0 ? (double)FalsePositive / (FalsePositive + TrueNegative) : 0;
    public double F1Score => Precision + TruePositiveRate > 0 ? 2 * Precision * TruePositiveRate / (Precision + TruePositiveRate) : 0;
    public double RawScore => TruePositive * 10 - FalseNegative * 7 - FalsePositive * 10;

    /// <summary>
    /// 加权错误代价：漏报权重 1，误报权重为 <paramref name="falsePositiveCostRatio"/>。数值越小越好。
    /// 与训练器的代价敏感阈值选择使用同一目标函数。
    /// </summary>
    public double WeightedCost(double falsePositiveCostRatio) =>
        FalseNegative + falsePositiveCostRatio * FalsePositive;
    public TimeSpan AverageScanTime => Total > 0 ? TimeSpan.FromTicks(Elapsed.Ticks / Total) : TimeSpan.Zero;

    public static EvaluationResult Create(
        string mode,
        long truePositive,
        long falseNegative,
        long falsePositive,
        long trueNegative,
        long failed,
        TimeSpan elapsed,
        IReadOnlyList<EvaluationScore> scores)
    {
        return new EvaluationResult(
            mode,
            truePositive,
            falseNegative,
            falsePositive,
            trueNegative,
            failed,
            elapsed,
            ComputeAuc(scores),
            ComputeAuprc(scores));
    }

    private static double? ComputeAuc(IReadOnlyList<EvaluationScore> scores)
    {
        int positiveCount = scores.Count(s => s.IsMalicious);
        int negativeCount = scores.Count - positiveCount;
        if (positiveCount == 0 || negativeCount == 0)
            return null;

        var ordered = scores.OrderBy(s => s.Probability).ToList();
        double positiveRankSum = 0;
        int rank = 1;

        for (int i = 0; i < ordered.Count;)
        {
            int j = i + 1;
            while (j < ordered.Count && ordered[j].Probability.Equals(ordered[i].Probability))
                j++;

            double averageRank = (rank + rank + (j - i) - 1) / 2.0;
            for (int k = i; k < j; k++)
            {
                if (ordered[k].IsMalicious)
                    positiveRankSum += averageRank;
            }

            rank += j - i;
            i = j;
        }

        return (positiveRankSum - positiveCount * (positiveCount + 1) / 2.0) / (positiveCount * negativeCount);
    }

    private static double? ComputeAuprc(IReadOnlyList<EvaluationScore> scores)
    {
        int positiveCount = scores.Count(s => s.IsMalicious);
        if (positiveCount == 0)
            return null;

        var ordered = scores.OrderByDescending(s => s.Probability).ToList();
        int truePositive = 0;
        int falsePositive = 0;
        double previousRecall = 0;
        double area = 0;

        foreach (var score in ordered)
        {
            if (score.IsMalicious)
                truePositive++;
            else
                falsePositive++;

            if (!score.IsMalicious)
                continue;

            double recall = (double)truePositive / positiveCount;
            double precision = (double)truePositive / (truePositive + falsePositive);
            area += (recall - previousRecall) * precision;
            previousRecall = recall;
        }

        return area;
    }
}

internal readonly record struct LatencySample(
    int Bucket,
    bool Adaptive,
    double FlashStageMs,
    double EscalationReadMs,
    double ProExtractionMs,
    double ProInferenceMs,
    double ExtractionMs,
    double InferenceMs)
{
    public double TotalMs => Adaptive
        ? FlashStageMs + EscalationReadMs + ProExtractionMs + ProInferenceMs
        : ExtractionMs + InferenceMs;
}

/// <summary>
/// 仅在 --latency 下使用：通过 <see cref="ModelInvoker.ScanPhaseObserver"/>（Flash/Pro）或
/// <see cref="ModelInvoker.AdaptiveScanPhaseObserver"/>（Adaptive）记录每个样本各阶段耗时，并按文件大小分桶。
/// 前 <see cref="WarmUp"/> 个样本只用于预热，不计入统计。仅支持串行扫描。
/// </summary>
internal sealed class LatencyCollector
{
    public const int WarmUpCount = 200;
    public static readonly string[] BucketNames = ["<512KB", "512KB-10MB", ">10MB"];

    private readonly List<LatencySample> _samples = new();
    private readonly bool _adaptive;
    private int _seen;
    private int _pendingBucket;
    private bool _recordPending;

    public LatencyCollector(int sampleCount, bool adaptive = false)
    {
        _adaptive = adaptive;
        // 样本很少时只预热一半，保证统计里还有样本。
        WarmUp = Math.Min(WarmUpCount, sampleCount / 2);
    }

    public int WarmUp { get; }

    public bool Adaptive => _adaptive;

    /// <summary>每个样本扫描前调用：确定大小分桶，并决定它是否计入统计。</summary>
    public void Begin(string path)
    {
        _recordPending = _seen++ >= WarmUp;
        _pendingBucket = GetBucket(new FileInfo(path).Length);
    }

    /// <summary>由 <see cref="ModelInvoker.ScanPhaseObserver"/> 在扫描内部回调。</summary>
    public void Observe(TimeSpan extraction, TimeSpan inference)
    {
        if (_recordPending)
            _samples.Add(new LatencySample(
                _pendingBucket,
                false,
                0,
                0,
                0,
                0,
                extraction.TotalMilliseconds,
                inference.TotalMilliseconds));
    }

    /// <summary>由 <see cref="ModelInvoker.AdaptiveScanPhaseObserver"/> 在扫描内部回调。</summary>
    public void ObserveAdaptive(AdaptiveScanPhases phases)
    {
        if (_recordPending)
            _samples.Add(new LatencySample(
                _pendingBucket,
                true,
                phases.FlashStage.TotalMilliseconds,
                phases.EscalationRead.TotalMilliseconds,
                phases.ProExtraction.TotalMilliseconds,
                phases.OnnxInference.TotalMilliseconds,
                0,
                0));
    }

    public List<LatencySample> SamplesIn(int bucket)
    {
        return bucket < BucketNames.Length
            ? _samples.Where(s => s.Bucket == bucket).ToList()
            : _samples.ToList();
    }

    private static int GetBucket(long fileSize)
    {
        if (fileSize < 512 * 1024) return 0;
        return fileSize <= 10 * 1024 * 1024 ? 1 : 2;
    }
}

internal sealed class EvaluationOptions
{
    private static readonly string[] AllModes = ["flash", "pro", "adaptive"];
    public bool ShowHelp { get; private init; }
    public IReadOnlyList<string> Modes { get; private init; } = AllModes;
    public string? BlackFolder { get; private init; }
    public string? WhiteFolder { get; private init; }
    public int? LimitPerClass { get; private init; }
    public int Seed { get; private init; } = 42;
    public string? CsvPath { get; private init; }
    public string? HoldoutListPath { get; private init; }
    public string? FlashModelPath { get; private init; }
    public string? ProModelPath { get; private init; }
    public string? AdaptiveModelDirectory { get; private init; }
    public bool UseFixedThreshold { get; private init; }
    public bool Latency { get; private init; }
    public bool CsvAll { get; private init; }
    public int Jobs { get; private init; } = 1;

    public static EvaluationOptions Parse(string[] args)
    {
        if (args.Length == 0)
            return new EvaluationOptions();

        var options = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg is "-h" or "--help" or "/?")
                return new EvaluationOptions { ShowHelp = true };

            if (!arg.StartsWith("--", StringComparison.Ordinal))
                continue;

            string key = arg[2..].ToLowerInvariant();
            if (key is not ("mode" or "black" or "white" or "limit" or "seed" or "csv" or "holdout" or
                "flash-model" or "pro-model" or "adaptive-model" or "fixed-threshold" or "latency" or "csv-all" or "jobs"))
                throw new ArgumentException($"未知选项: {arg}");
            string? value = i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal)
                ? args[++i]
                : null;
            options[key] = value;
        }

        string mode = Get(options, "mode") ?? "all";
        if (!mode.Equals("all", StringComparison.OrdinalIgnoreCase) && !AllModes.Contains(mode, StringComparer.OrdinalIgnoreCase))
            throw new ArgumentException($"未知模式: {mode}，请使用 all、flash、pro 或 adaptive。");
        IReadOnlyList<string> modes = mode.Equals("all", StringComparison.OrdinalIgnoreCase)
            ? AllModes
            : [mode.ToLowerInvariant()];

        return new EvaluationOptions
        {
            Modes = modes,
            BlackFolder = Get(options, "black"),
            WhiteFolder = Get(options, "white"),
            LimitPerClass = int.TryParse(Get(options, "limit"), out int limit) ? limit : null,
            Seed = int.TryParse(Get(options, "seed"), out int seed) ? seed : 42,
            CsvPath = Get(options, "csv"),
            HoldoutListPath = Get(options, "holdout"),
            FlashModelPath = Get(options, "flash-model"),
            ProModelPath = Get(options, "pro-model"),
            AdaptiveModelDirectory = Get(options, "adaptive-model"),
            UseFixedThreshold = options.ContainsKey("fixed-threshold"),
            Latency = options.ContainsKey("latency"),
            CsvAll = options.ContainsKey("csv-all"),
            Jobs = int.TryParse(Get(options, "jobs"), out int jobs) && jobs > 0 ? jobs : 1
        };
    }

    private static string? Get(Dictionary<string, string?> options, string key)
    {
        return options.TryGetValue(key, out string? value) && !string.IsNullOrWhiteSpace(value)
            ? value
            : null;
    }
}

internal sealed class StableRandom
{
    public static readonly Random Shared = new(44);
}
