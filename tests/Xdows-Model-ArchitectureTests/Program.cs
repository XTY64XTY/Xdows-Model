using System.Diagnostics;
using Microsoft.ML;
using Xdows_Model_ArchitectureTests;
using Xdows_Model_Config;
using Xdows_Model_Invoker;
using Xdows_Model_Maker;
using Xdows_Model_Caller;

if (args.Length > 0 && args[0].Equals("--benchmark-pro-prepare", StringComparison.OrdinalIgnoreCase))
{
    RunProPreparationBenchmark(
        args.Length > 1 ? int.Parse(args[1]) : 200,
        args.Length > 2 ? args[2] : @"D:\Code\Model\Files\Black",
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\White");
    return;
}

if (args.Length > 0 && args[0].Equals("--benchmark-standard-train", StringComparison.OrdinalIgnoreCase))
{
    RunStandardTrainingBenchmark(
        args.Length > 1 ? int.Parse(args[1]) : 200,
        args.Length > 2 ? args[2] : @"D:\Code\Model\Files\Black",
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\White");
    return;
}

if (args.Length > 0 && args[0].Equals("--check-flash-region-equivalence", StringComparison.OrdinalIgnoreCase))
{
    // 需要真实样本目录：[每类随机文件数=2500] [黑样本目录] [白样本目录] [每类 512KB-10MB 与 >10MB 文件数=300] [种子]。
    FlashRegionEquivalenceTests.Run(
        args.Length > 2 ? args[2] : @"D:\Code\Model\Files\Black",
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\White",
        args.Length > 1 ? int.Parse(args[1]) : 2500,
        args.Length > 4 ? int.Parse(args[4]) : 300,
        args.Length > 5 ? int.Parse(args[5]) : 20261220);
    return;
}

if (args.Length > 0 && args[0].Equals("--check-pro-equivalence", StringComparison.OrdinalIgnoreCase))
{
    // 需要真实样本目录：[每类随机文件数=300] [黑样本目录] [白样本目录] [每类 >10MB 文件数=12] [种子=20261220]。
    ProFeatureEquivalenceTests.Run(
        args.Length > 2 ? args[2] : @"D:\Code\Model\Files\Black",
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\White",
        args.Length > 1 ? int.Parse(args[1]) : 300,
        args.Length > 4 ? int.Parse(args[4]) : 12,
        args.Length > 5 ? int.Parse(args[5]) : 20261220);
    return;
}

if (args.Length > 0 && args[0].Equals("--capture-full-features", StringComparison.OrdinalIgnoreCase))
{
    // 需要真实样本目录：[采集文件] [每类随机文件数=300] [黑样本目录] [白样本目录] [每类 >10MB 文件数=12] [种子] [重复次数=3] [每类最大文件数=0]。
    FullFeatureCaptureTests.Capture(
        args[1],
        args.Length > 2 ? int.Parse(args[2]) : 300,
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\Black",
        args.Length > 4 ? args[4] : @"D:\Code\Model\Files\White",
        args.Length > 5 ? int.Parse(args[5]) : 12,
        args.Length > 8 ? int.Parse(args[8]) : 0,
        args.Length > 6 ? int.Parse(args[6]) : 20261220,
        args.Length > 7 ? int.Parse(args[7]) : 3);
    return;
}

if (args.Length > 0 && args[0].Equals("--time-extraction", StringComparison.OrdinalIgnoreCase))
{
    // [结果文件] [采集文件] [每桶每类文件数=12] [重复次数=6]：整文件 Standard/Pro 提取的 CPU 耗时（内存字节，取最小），
    // 结果文件已存在时与上一份结果按同一批文件配对。
    ExtractionTimingTests.Run(args[1], args[2], args.Length > 3 ? int.Parse(args[3]) : 12, args.Length > 4 ? int.Parse(args[4]) : 6);
    return;
}

if (args.Length > 0 && args[0].Equals("--profile-standard", StringComparison.OrdinalIgnoreCase))
{
    // [文件]：单个文件上 Standard 提取的分段耗时，用来定位剩余时间花在哪里。
    ExtractionTimingTests.Profile(args[1]);
    return;
}

if (args.Length > 0 && args[0].Equals("--time-adaptive-cascade", StringComparison.OrdinalIgnoreCase))
{
    // [结果文件] [每类随机文件数=250] [黑样本目录] [白样本目录] [每类 >10MB 文件数=8] [种子=20261221] [热重复次数=5]：
    // Adaptive 级联逐文件的首次触碰与热耗时；结果文件已存在时与上一份结果按同一批文件配对。
    AdaptiveCascadeTimingTests.Run(
        args[1],
        args.Length > 2 ? int.Parse(args[2]) : 250,
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\Black",
        args.Length > 4 ? args[4] : @"D:\Code\Model\Files\White",
        args.Length > 5 ? int.Parse(args[5]) : 8,
        args.Length > 6 ? int.Parse(args[6]) : 20261221,
        args.Length > 7 ? int.Parse(args[7]) : 5);
    return;
}

if (args.Length > 0 && args[0].Equals("--check-adaptive-read", StringComparison.OrdinalIgnoreCase))
{
    // [采集文件] [每类额外随机文件数=200] [黑样本目录] [白样本目录] [每类额外 >10MB 文件数=10] [种子=20261221]：
    // 级联升级到 Pro 时的整文件缓冲（head + 续读）必须与 File.ReadAllBytes 逐字节一致。
    FullFeatureCaptureTests.CheckWholeFileRead(
        args[1],
        args.Length > 2 ? int.Parse(args[2]) : 200,
        args.Length > 3 ? args[3] : @"D:\Code\Model\Files\Black",
        args.Length > 4 ? args[4] : @"D:\Code\Model\Files\White",
        args.Length > 5 ? int.Parse(args[5]) : 10,
        args.Length > 6 ? int.Parse(args[6]) : 20261221);
    return;
}

if (args.Length > 0 && args[0].Equals("--compare-full-features", StringComparison.OrdinalIgnoreCase))
{
    // [采集文件] [重复次数=3] [另存本次测量结果的采集文件]：按采集时的文件列表重新提取，要求与基线逐位一致，并输出基线/当前的分桶耗时。
    FullFeatureCaptureTests.Compare(args[1], args.Length > 2 ? int.Parse(args[2]) : 3, args.Length > 3 ? args[3] : null);
    return;
}

if (args.Length > 0 && args[0].Equals("--check-block-entropy-table", StringComparison.OrdinalIgnoreCase))
{
    BlockEntropyTableTests.Run();
    return;
}

if (args.Length > 0 && args[0].Equals("--check-native-parity", StringComparison.OrdinalIgnoreCase))
{
    // [留档文件] [Native DLL 目录] [每类随机文件数=150] [黑样本目录] [白样本目录] [每类 >10MB 文件数=6] [种子=20261221]。
    // 留档文件不存在：用该目录的 DLL 扫描并留档；已存在：用该目录的 DLL 重扫同一批文件，与留档逐位比对并对照 Managed。
    NativeParityTests.Run(
        args[1],
        args[2],
        args.Length > 3 ? int.Parse(args[3]) : 150,
        args.Length > 4 ? args[4] : @"D:\Code\Model\Files\Black",
        args.Length > 5 ? args[5] : @"D:\Code\Model\Files\White",
        args.Length > 6 ? int.Parse(args[6]) : 6,
        args.Length > 7 ? int.Parse(args[7]) : 20261221);
    return;
}

if (args.Length > 0 && args[0].Equals("--benchmark-threshold-sweep", StringComparison.OrdinalIgnoreCase))
{
    RunThresholdSweepBenchmark(args.Length > 1 ? int.Parse(args[1]) : 50_000);
    return;
}

if (args.Length > 0 && args[0].Equals("--capture-training-baseline", StringComparison.OrdinalIgnoreCase))
{
    TrainingPipelineWorkTests.CaptureBaseline(args.Length > 1 ? args[1] : null);
    return;
}

if (args.Length > 0 && args[0].Equals("--verify-training-pipeline", StringComparison.OrdinalIgnoreCase))
{
    if (args.Length < 2)
        throw new InvalidOperationException("--verify-training-pipeline 需要基线哈希文件路径。");
    TrainingPipelineWorkTests.VerifyTrainingPipeline(args[1]);
    return;
}

if (args.Length > 0 && args[0].Equals("--benchmark-pro-train", StringComparison.OrdinalIgnoreCase))
{
    RunProTrainingBenchmark(
        args.Length > 1 ? int.Parse(args[1]) : 2_000,
        args.Length > 2 ? int.Parse(args[2]) : 1,
        args.Length > 3 ? int.Parse(args[3]) : 40);
    return;
}

if (args.Length > 0 && args[0].Equals("--check-standard-missing-feature", StringComparison.OrdinalIgnoreCase))
{
    TrainingPipelineWorkTests.CheckStandardSkipsMissingFeatures(
        Path.Combine(Environment.SystemDirectory, "kernel32.dll"),
        Path.Combine(Environment.SystemDirectory, "notepad.exe"));
    return;
}

if (args.Length > 0 && args[0].Equals("--check-training-ui-output", StringComparison.OrdinalIgnoreCase))
{
    TrainingUiArchitectureTests.Run();
    return;
}

if (args.Length > 0 && args[0].Equals("--check-training-ui", StringComparison.OrdinalIgnoreCase))
{
    // 需要真实控制台（固定布局）：stdout 被重定向时结论为 SKIP。第二个参数是原始输出的捕获文件，
    // 之后可跟 --ctrl-c（会话中模拟 Ctrl+C，预期进程以 130 退出）或 --verify-ctrl-c（只校验上一步的捕获文件）。
    Environment.ExitCode = TrainingUiFixedLayoutSelfCheck.Run(
        args.Length > 1 && !args[1].StartsWith("--", StringComparison.Ordinal)
            ? args[1]
            : Path.Combine(Path.GetTempPath(), "xdows-training-ui-frame.txt"),
        args.Skip(1).ToArray());
    return;
}

AssertModelModeContract();
AssertDecision(1, 96, AdaptiveIntermediateDecision.FinalSafe, "Flash high-confidence safe exit");
AssertDecision(4, 96, AdaptiveIntermediateDecision.FinalSafe, "Flash safe-exit boundary");
AssertDecision(4.0001f, 96, AdaptiveIntermediateDecision.Escalate, "Flash value above safe-exit boundary");
AssertDecision(50, 96, AdaptiveIntermediateDecision.Escalate, "Flash uncertainty escalation");
AssertDecision(99, 96, AdaptiveIntermediateDecision.Escalate, "Flash suspicious result must reach Pro");
AssertDecision(8, 92, AdaptiveIntermediateDecision.FinalSafe, "Standard safe-exit boundary");
AssertDecision(8.0001f, 92, AdaptiveIntermediateDecision.Escalate, "Standard value above safe-exit boundary");
AssertDecision(99, 92, AdaptiveIntermediateDecision.Escalate, "Standard suspicious result must reach Pro");

string peSamplePath = Path.Combine(Environment.SystemDirectory, "notepad.exe");
AssertAdaptiveInvoker(peSamplePath);
byte[] peBytes = File.ReadAllBytes(peSamplePath);
float[] standardFeatures = FeatureExtractor.ExtractFromBytes(peBytes).ToFloatArray();
float[] flashFeatures = FlashFeatureExtractor.ExtractFromBytes(peBytes).ToFloatArray();
float[] composed = AdaptiveFeatureComposer.ComposePro(peBytes, standardFeatures, flashFeatures);
float[] expected = ProHybridFeatureExtractor.ExtractFromBytes(peBytes).ToFloatArray();
if (composed.Length != expected.Length)
    throw new InvalidOperationException("Adaptive Pro composition length mismatch.");
for (int i = 0; i < composed.Length; i++)
{
    if (Math.Abs(composed[i] - expected[i]) > 0.00001f)
        throw new InvalidOperationException($"Adaptive Pro composition differs at feature {i}.");
}

Console.WriteLine("PASS: Adaptive intermediate stages cannot create a positive verdict.");

AssertStandardThresholdSelection();
AssertStandardStratifiedSplit();
AssertProFeatureCacheReuse();
AssertProBranchCopy();
AssertThresholdSweepEquivalence();
AssertCostSensitiveThresholdSelection();
AssertCostSensitiveWeightResolution();
AssertThresholdManifestRoundTrip();
AssertThresholdManifestRejection();
AssertThreeTierVerdict();
AssertProParallelScoringEquivalence();
AssertTrainingThreadResolution();
AssertModelDirectoryLayout();
FeatureCacheStoreArchitectureTests.Run(
    peSamplePath,
    Path.Combine(Environment.SystemDirectory, "kernel32.dll"));
SingleModelTrainingTests.Run(
    Path.Combine(Environment.SystemDirectory, "kernel32.dll"),
    peSamplePath);
TrainingPipelineWorkTests.RunDefaultChecks(
    Path.Combine(Environment.SystemDirectory, "kernel32.dll"),
    peSamplePath);
ProImportBehaviorArchitectureTests.Run(peSamplePath);
BrewTotalEngineProtocolTests.Run(peSamplePath);
TrainingUiArchitectureTests.Run();
Console.WriteLine("PASS: Standard training policy preserves class balance and optimizes recall under an FPR cap.");
Console.WriteLine("PASS: Pro training reuses prepared features and branch copies preserve feature values.");
Console.WriteLine("PASS: Threshold sweep matches the exhaustive per-row confusion matrix.");
Console.WriteLine("PASS: Cost-sensitive threshold selection minimizes the weighted error cost.");
Console.WriteLine("PASS: Positive-class weight follows the configured false-positive cost ratio.");
Console.WriteLine("PASS: Threshold manifests round-trip and invalid manifests fall back to the configured threshold.");
Console.WriteLine("PASS: Parallel Pro branch scoring reproduces the single-threaded fusion features.");
Console.WriteLine("PASS: LightGBM thread resolution prefers physical cores and honors explicit overrides.");

static void AssertModelModeContract()
{
    if ((int)ModelMode.Standard != 0 ||
        (int)ModelMode.Flash != 1 ||
        (int)ModelMode.Pro != 2 ||
        (int)ModelMode.Adaptive != 3)
    {
        throw new InvalidOperationException("Model mode values no longer match the native ABI contract.");
    }

    Console.WriteLine("PASS: Adaptive model mode matches the native ABI contract.");
}

static void AssertAdaptiveInvoker(string samplePath)
{
    ModelInvoker.InitializeAdaptive();
    try
    {
        if (!ModelInvoker.IsInitialized ||
            !ModelInvoker.IsAdaptiveMode ||
            ModelInvoker.CurrentMode != ModelMode.Adaptive)
        {
            throw new InvalidOperationException("ModelInvoker did not enter Adaptive mode.");
        }

        var (_, probability) = ModelInvoker.ScanFile(samplePath);
        if (!float.IsFinite(probability) || probability < 0 || probability > 100)
            throw new InvalidOperationException($"Adaptive probability is invalid: {probability}.");
    }
    finally
    {
        ModelInvoker.UnloadModel();
    }

    Console.WriteLine("PASS: ModelInvoker initializes and scans through Adaptive mode.");
}

static void AssertDecision(float probability, double threshold, AdaptiveIntermediateDecision expected, string scenario)
{
    var actual = AdaptiveDecisionPolicy.EvaluateIntermediate(probability, threshold);
    if (actual != expected)
        throw new InvalidOperationException($"{scenario}: expected {expected}, got {actual}.");
}

static void AssertThreeTierVerdict()
{
    const float fixedThreshold = 92.0f;
    const float recommendedThreshold = 56.45f;

    void Expect(ScanVerdict expected, float probability, string scenario)
    {
        var actual = ModelInvoker.ClassifyVerdict(probability, fixedThreshold, recommendedThreshold);
        if (actual != expected)
            throw new InvalidOperationException(
                $"{scenario}: probability {probability} with fixed {fixedThreshold}, recommended {recommendedThreshold} " +
                $"should be {expected}, got {actual}.");
    }

    // 输出 >= 固定阈值 → Malware
    Expect(ScanVerdict.Malware, 92.0f, "Malware at fixed threshold boundary");
    Expect(ScanVerdict.Malware, 92.5f, "Malware above fixed threshold");
    Expect(ScanVerdict.Malware, 100.0f, "Malware at maximum");

    // 固定阈值 > 输出 >= 推荐阈值 → Suspicious
    Expect(ScanVerdict.Suspicious, 91.99f, "Suspicious just below fixed threshold");
    Expect(ScanVerdict.Suspicious, 80.0f, "Suspicious mid zone");
    Expect(ScanVerdict.Suspicious, 56.45f, "Suspicious at recommended threshold boundary");

    // 输出 < 推荐阈值 → Clean
    Expect(ScanVerdict.Clean, 56.44f, "Clean just below recommended threshold");
    Expect(ScanVerdict.Clean, 0.0f, "Clean at zero");

    // 退化：推荐阈值 == 固定阈值时无 Suspicious 区间
    if (ModelInvoker.ClassifyVerdict(92.0f, fixedThreshold, fixedThreshold) != ScanVerdict.Malware ||
        ModelInvoker.ClassifyVerdict(91.99f, fixedThreshold, fixedThreshold) != ScanVerdict.Clean)
    {
        throw new InvalidOperationException("Degenerate equal thresholds must collapse to two-tier verdicts.");
    }

    // 异常清单：推荐阈值高于固定阈值时仍先比较固定阈值（Suspicious 区间为空）
    if (ModelInvoker.ClassifyVerdict(96.0f, fixedThreshold, 95.0f) != ScanVerdict.Malware ||
        ModelInvoker.ClassifyVerdict(93.0f, fixedThreshold, 95.0f) != ScanVerdict.Malware ||
        ModelInvoker.ClassifyVerdict(91.0f, fixedThreshold, 95.0f) != ScanVerdict.Clean)
    {
        throw new InvalidOperationException("Fixed threshold must be consulted before the recommended threshold.");
    }

    Console.WriteLine("PASS: Three-tier verdict maps probability against fixed and recommended thresholds.");
}

static void AssertModelDirectoryLayout()
{
    if (ModelLayout.ModelDirectoryName != "Models")
        throw new InvalidOperationException($"模型子目录名应为 Models，实际 {ModelLayout.ModelDirectoryName}。");

    string resolved = ModelLayout.ResolveModelDirectory(@"C:\app");
    if (resolved != Path.Combine(@"C:\app", "Models"))
        throw new InvalidOperationException($"模型目录解析结果错误：{resolved}。");

    // 训练端复制产物的目标目录，必须与推理端读取模型的目录是同一个。
    string? invokerModelDirectory = TrainingOutputCopier.FindInvokerModelDirectory(AppContext.BaseDirectory);
    if (invokerModelDirectory is null)
        throw new InvalidOperationException("从测试输出目录向上没有找到 Xdows-Model-Invoker 源目录。");
    if (Path.GetFileName(invokerModelDirectory) != ModelLayout.ModelDirectoryName ||
        Path.GetFileName(Path.GetDirectoryName(invokerModelDirectory)) != "Xdows-Model-Invoker")
    {
        throw new InvalidOperationException($"训练端复制目标目录不是 Xdows-Model-Invoker\\Models：{invokerModelDirectory}。");
    }

    // 源目录里的模型清单必须完整，缺一个都会让推理端加载失败。
    foreach (string required in ModelLayout.RequiredFileNames)
    {
        string path = Path.Combine(invokerModelDirectory, required);
        if (!File.Exists(path))
            throw new InvalidOperationException($"Invoker 源模型目录缺少 {required}：{path}。");
    }

    // 构建输出必须保留 Models 子目录，否则 ModelInvoker.EnsureModelAvailable 找不到模型。
    string outputModelDirectory = ModelLayout.ResolveModelDirectory(AppContext.BaseDirectory);
    if (!Directory.Exists(outputModelDirectory))
        throw new InvalidOperationException($"测试输出目录里没有 Models 子目录：{outputModelDirectory}。");
    foreach (string required in ModelLayout.RequiredFileNames)
    {
        string path = Path.Combine(outputModelDirectory, required);
        if (!File.Exists(path))
            throw new InvalidOperationException($"构建输出没有把 {required} 复制到 {outputModelDirectory}。");
    }

    Console.WriteLine($"PASS: 模型统一放在 {ModelLayout.ModelDirectoryName} 子目录，源目录与构建输出都已就位。");
}

static void AssertStandardThresholdSelection()
{
    var rows = new List<ThresholdEvaluationRow>
    {
        new() { Label = true, Probability = 0.95f },
        new() { Label = true, Probability = 0.85f },
        new() { Label = false, Probability = 0.91f },
        new() { Label = false, Probability = 0.80f },
        new() { Label = false, Probability = 0.30f },
        new() { Label = false, Probability = 0.20f }
    };

    var result = StandardTrainingPolicy.FindThresholdAtMaximumFalsePositiveRate(rows, 0.25);
    if (result.Metrics.TruePositiveRate != 1.0 || result.Metrics.FalsePositiveRate > 0.25)
        throw new InvalidOperationException("Standard threshold selection did not maximize recall under the FPR cap.");
}

static void AssertStandardStratifiedSplit()
{
    var rows = Enumerable.Range(0, 20)
        .Select(index => new BinaryTrainingData
        {
            Features = new float[FileFeatures.FeatureCount],
            Label = index < 10
        })
        .ToList();

    var split = StandardTrainingPolicy.CreateStratifiedHoldout(rows, 0.2, 43846);
    if (split.Test.Count != 4 || split.Test.Count(row => row.Label) != 2 || split.Test.Count(row => !row.Label) != 2)
        throw new InvalidOperationException("Standard holdout is not stratified by class.");
}

static void AssertProFeatureCacheReuse()
{
    var preparedFeatures = new float[FeatureSchema.ProHybridFeatureCount];
    var data = new List<FileData>
    {
        new()
        {
            FilePath = @"Z:\path-that-must-not-be-read.exe",
            Label = true,
            ProFeatures = preparedFeatures,
            ProFeaturesAttempted = true
        }
    };

    ProFeatureCache cache = ProFeatureCache.Build(data);
    if (cache.FailedCount != 0 || cache.Entries.Count != 1 ||
        !ReferenceEquals(preparedFeatures, cache.Entries[0].Features))
    {
        throw new InvalidOperationException("Pro feature cache did not reuse the prepared feature vector.");
    }
}

static void AssertProBranchCopy()
{
    float[] features = Enumerable.Range(0, FeatureSchema.ProHybridFeatureCount).Select(index => (float)index).ToArray();
    foreach (ProBranch branch in Enum.GetValues<ProBranch>())
    {
        float[] expected = ProStackingTrainer.ExtractBranch(features, branch);
        var actual = new float[expected.Length];
        ProStackingTrainer.CopyBranch(features, branch, actual);
        if (!expected.SequenceEqual(actual))
            throw new InvalidOperationException($"Pro {branch} branch copy changed feature values.");
    }
}

static void AssertTrainingThreadResolution()
{
    int logicalCoreCount = Math.Max(1, Environment.ProcessorCount);
    int physicalCoreCount = TrainingHardware.PhysicalCoreCount;
    if (physicalCoreCount < 1 || physicalCoreCount > logicalCoreCount)
        throw new InvalidOperationException($"Physical core count {physicalCoreCount} is outside 1..{logicalCoreCount}.");

    if (TrainingHardware.ResolveTrainingThreadCount(null) != physicalCoreCount)
        throw new InvalidOperationException("Default LightGBM thread count must fall back to the physical core count.");

    if (TrainingHardware.ResolveTrainingThreadCount(2) != Math.Min(2, logicalCoreCount))
        throw new InvalidOperationException("Explicit LightGBM thread count was not honored.");

    if (TrainingHardware.ResolveTrainingThreadCount(logicalCoreCount * 4) != logicalCoreCount)
        throw new InvalidOperationException("LightGBM thread count must be clamped to the logical core count.");

    if (TrainingHardware.ResolveTrainingThreadCount(0) != physicalCoreCount ||
        TrainingHardware.ResolveTrainingThreadCount(-1) != physicalCoreCount)
    {
        throw new InvalidOperationException("Non-positive thread overrides must fall back to the physical core count.");
    }

    Console.WriteLine($"  INFO logicalCores={logicalCoreCount} physicalCores={physicalCoreCount}");
}

static void AssertProParallelScoringEquivalence()
{
    var random = new Random(43846);
    var samples = new List<ProStackingSample>(400);
    for (int index = 0; index < 400; index++)
    {
        bool label = (index & 1) == 0;
        var features = new float[FeatureSchema.ProHybridFeatureCount];
        for (int featureIndex = 0; featureIndex < features.Length; featureIndex++)
            features[featureIndex] = (float)(random.NextDouble() + (label ? 0.05 : 0));
        samples.Add(new ProStackingSample(features, label));
    }

    var config = new TrainingConfig
    {
        ProNumberOfIterations = 5,
        ProNumberOfLeaves = 7,
        ProMinimumExampleCountPerLeaf = 5,
        ProMaxParallelBranches = 1
    };
    var trainer = new ProStackingTrainer(new MLContext(seed: config.RandomSeed), config, new ProGbdtLearner());
    int[] indices = Enumerable.Range(0, samples.Count).ToArray();
    IReadOnlyList<ProBranchModel> branchModels = trainer.TrainBranches(samples, indices, 1, 1);

    List<ProFusionTrainingData> serial = trainer.ScoreSamples(samples, indices, branchModels, maxWorkerCount: 1);
    List<ProFusionTrainingData> parallel = trainer.ScoreSamples(samples, indices, branchModels);
    if (serial.Count != parallel.Count)
        throw new InvalidOperationException("Parallel Pro scoring returned a different row count.");

    for (int index = 0; index < serial.Count; index++)
    {
        if (serial[index].Label != parallel[index].Label ||
            !serial[index].Features.SequenceEqual(parallel[index].Features))
        {
            throw new InvalidOperationException($"Parallel Pro scoring changed fusion row {index}.");
        }
    }
}

static void AssertThresholdManifestRoundTrip()
{
    string directory = Path.Combine(Path.GetTempPath(), "xdows-threshold-" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(directory);
    try
    {
        string modelPath = Path.Combine(directory, "Xdows-Model-Pro.onnx");
        File.WriteAllText(modelPath, "placeholder");

        var saved = new ModelThresholdManifest
        {
            ModelMode = nameof(ModelMode.Pro),
            RecommendedThreshold = 56.45,
            SelectionMethod = "代价敏感（1 误报 = 2.65 漏报）",
            FalsePositiveCostRatio = 2.65,
            FalseNegative = 12,
            FalsePositive = 3,
            TruePositiveRate = 0.96,
            FalsePositiveRate = 0.0005,
            EvaluatedSamples = 6000,
            GeneratedAt = "2026-08-06 00:00:00"
        };
        saved.Save(modelPath);

        string expectedPath = Path.Combine(directory, "Xdows-Model-Pro" + ModelThresholdManifest.FileSuffix);
        if (!File.Exists(expectedPath))
            throw new InvalidOperationException($"Threshold manifest was not written to {expectedPath}.");

        if (!ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Pro), out ModelThresholdManifest? loaded, out string? failure))
            throw new InvalidOperationException($"Threshold manifest failed to load: {failure}");

        if (Math.Abs(loaded!.RecommendedThreshold - saved.RecommendedThreshold) > 0.000001 ||
            loaded.FalseNegative != saved.FalseNegative ||
            loaded.FalsePositive != saved.FalsePositive ||
            loaded.SelectionMethod != saved.SelectionMethod)
        {
            throw new InvalidOperationException("Threshold manifest did not round-trip its calibrated operating point.");
        }
    }
    finally
    {
        Directory.Delete(directory, recursive: true);
    }
}

static void AssertThresholdManifestRejection()
{
    string directory = Path.Combine(Path.GetTempPath(), "xdows-threshold-bad-" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(directory);
    try
    {
        string modelPath = Path.Combine(directory, "Xdows-Model.onnx");
        File.WriteAllText(modelPath, "placeholder");
        string manifestPath = ModelThresholdManifest.ResolvePath(modelPath);

        if (ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Standard), out _, out string? missingReason))
            throw new InvalidOperationException("A missing manifest must not be reported as loaded.");
        if (missingReason != null)
            throw new InvalidOperationException("A missing manifest is expected, so it must not report a failure reason.");

        File.WriteAllText(manifestPath, "{ not json");
        if (ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Standard), out _, out string? corruptReason))
            throw new InvalidOperationException("A corrupt manifest must be rejected.");
        if (string.IsNullOrEmpty(corruptReason))
            throw new InvalidOperationException("A corrupt manifest must explain why it was rejected.");

        new ModelThresholdManifest
        {
            ModelMode = nameof(ModelMode.Pro),
            RecommendedThreshold = 50
        }.Save(modelPath);
        if (ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Standard), out _, out string? modeReason))
            throw new InvalidOperationException("A manifest for another model mode must be rejected.");
        if (string.IsNullOrEmpty(modeReason))
            throw new InvalidOperationException("A mode mismatch must explain why it was rejected.");

        new ModelThresholdManifest
        {
            ModelMode = nameof(ModelMode.Standard),
            RecommendedThreshold = 150
        }.Save(modelPath);
        if (ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Standard), out _, out string? rangeReason))
            throw new InvalidOperationException("An out-of-range threshold must be rejected.");
        if (string.IsNullOrEmpty(rangeReason))
            throw new InvalidOperationException("An out-of-range threshold must explain why it was rejected.");

        new ModelThresholdManifest
        {
            SchemaVersion = ModelThresholdManifest.CurrentSchemaVersion + 1,
            ModelMode = nameof(ModelMode.Standard),
            RecommendedThreshold = 50
        }.Save(modelPath);
        if (ModelThresholdManifest.TryLoad(modelPath, nameof(ModelMode.Standard), out _, out string? versionReason))
            throw new InvalidOperationException("An unknown manifest version must be rejected.");
        if (string.IsNullOrEmpty(versionReason))
            throw new InvalidOperationException("An unknown manifest version must explain why it was rejected.");
    }
    finally
    {
        Directory.Delete(directory, recursive: true);
    }
}

static void AssertCostSensitiveThresholdSelection()
{
    var rows = new List<ThresholdEvaluationRow>
    {
        new() { Label = true, Probability = 0.99f },
        new() { Label = true, Probability = 0.80f },
        new() { Label = true, Probability = 0.60f },
        new() { Label = false, Probability = 0.70f },
        new() { Label = false, Probability = 0.10f }
    };

    var sweep = new ThresholdSweep(rows);
    foreach (double ratio in new[] { 0.5, 1.0, 2.65, 10.0 })
    {
        CostThresholdSelection selection = CostSensitiveThreshold.FindMinimumCostThreshold(sweep, ratio);

        double exhaustiveBestCost = double.PositiveInfinity;
        for (double threshold = 0.1; threshold <= 99.9001; threshold += 0.01)
        {
            ThresholdMetrics metrics = ModelTrainer.ComputeThresholdMetrics(rows, threshold);
            double cost = CostSensitiveThreshold.ComputeCost(metrics, ratio);
            if (cost < exhaustiveBestCost)
                exhaustiveBestCost = cost;
        }

        if (Math.Abs(selection.Cost - exhaustiveBestCost) > 0.000001)
        {
            throw new InvalidOperationException(
                $"Cost-sensitive threshold at ratio {ratio} found cost {selection.Cost}, exhaustive scan found {exhaustiveBestCost}.");
        }

        if (Math.Abs(CostSensitiveThreshold.ComputeCost(selection.Metrics, ratio) - selection.Cost) > 0.000001)
            throw new InvalidOperationException("Reported cost does not match the reported confusion matrix.");
    }

    CostThresholdSelection cheapFalsePositive = CostSensitiveThreshold.FindMinimumCostThreshold(sweep, 0.25);
    CostThresholdSelection expensiveFalsePositive = CostSensitiveThreshold.FindMinimumCostThreshold(sweep, 20.0);
    if (expensiveFalsePositive.Metrics.FalsePositive > cheapFalsePositive.Metrics.FalsePositive)
        throw new InvalidOperationException("A higher false-positive cost must not increase the accepted false positives.");
    if (expensiveFalsePositive.Threshold < cheapFalsePositive.Threshold)
        throw new InvalidOperationException("A higher false-positive cost must not lower the selected threshold.");

    if (Math.Abs(CostSensitiveThreshold.BayesOptimalThreshold(1.0) - 50.0) > 0.000001)
        throw new InvalidOperationException("Equal costs must map to a 50% Bayes-optimal threshold.");
}

static void AssertCostSensitiveWeightResolution()
{
    var config = new TrainingConfig { FalsePositiveCostRatio = 4.0 };
    if (Math.Abs(config.ResolveWeightOfPositiveExamples() - 0.25) > 0.000001)
        throw new InvalidOperationException("Positive-class weight must be the reciprocal of the false-positive cost ratio.");

    config.UseCostSensitiveTrainingWeight = false;
    if (Math.Abs(config.ResolveWeightOfPositiveExamples() - 1.0) > 0.000001)
        throw new InvalidOperationException("Disabling cost-sensitive training must restore an unweighted objective.");

    config.WeightOfPositiveExamples = 0.5;
    if (Math.Abs(config.ResolveWeightOfPositiveExamples() - 0.5) > 0.000001)
        throw new InvalidOperationException("An explicit positive-class weight must override the derived value.");

    var invalid = new TrainingConfig { FalsePositiveCostRatio = 0 };
    try
    {
        invalid.ResolveWeightOfPositiveExamples();
        throw new InvalidOperationException("A non-positive cost ratio must be rejected.");
    }
    catch (InvalidOperationException ex) when (ex.Message.Contains("误报代价比"))
    {
    }
}

static void AssertThresholdSweepEquivalence()
{
    var random = new Random(7);
    var rows = new List<ThresholdEvaluationRow>();
    for (int index = 0; index < 500; index++)
    {
        bool label = index % 3 == 0;
        rows.Add(new ThresholdEvaluationRow
        {
            Label = label,
            Probability = (float)(random.NextDouble() * (label ? 1.0 : 0.9))
        });
    }
    rows.Add(new ThresholdEvaluationRow { Label = true, Probability = 0f });
    rows.Add(new ThresholdEvaluationRow { Label = false, Probability = 1f });
    rows.Add(new ThresholdEvaluationRow { Label = true, Probability = float.NaN });
    rows.Add(new ThresholdEvaluationRow { Label = false, Probability = float.NaN });

    for (double threshold = 0; threshold <= 100.0001; threshold += 0.1)
    {
        ThresholdMetrics expected = ComputeThresholdMetricsExhaustively(rows, threshold);
        ThresholdMetrics actual = ModelTrainer.ComputeThresholdMetrics(rows, threshold);
        if (expected != actual)
            throw new InvalidOperationException($"Threshold sweep disagrees with the exhaustive scan at {threshold:F1}.");
    }
}

static ThresholdMetrics ComputeThresholdMetricsExhaustively(List<ThresholdEvaluationRow> rows, double threshold)
{
    long truePositive = 0;
    long falseNegative = 0;
    long falsePositive = 0;
    long trueNegative = 0;

    foreach (ThresholdEvaluationRow row in rows)
    {
        bool predictedPositive = row.Probability * 100 >= threshold;
        if (row.Label && predictedPositive)
            truePositive++;
        else if (row.Label)
            falseNegative++;
        else if (predictedPositive)
            falsePositive++;
        else
            trueNegative++;
    }

    return ModelTrainer.CreateThresholdMetrics(truePositive, falseNegative, falsePositive, trueNegative);
}

static void RunStandardTrainingBenchmark(int sampleCountPerClass, string sourceBlack, string sourceWhite)
{
    string benchmarkRoot = Path.Combine(Path.GetTempPath(), $"xdows-model-standard-benchmark-{Guid.NewGuid():N}");
    string blackFolder = Path.Combine(benchmarkRoot, "Black");
    string whiteFolder = Path.Combine(benchmarkRoot, "White");
    Directory.CreateDirectory(blackFolder);
    Directory.CreateDirectory(whiteFolder);

    try
    {
        CopySamples(sourceBlack, blackFolder, sampleCountPerClass, skipCount: 0);
        CopySamples(sourceWhite, whiteFolder, sampleCountPerClass, skipCount: sampleCountPerClass);

        List<FileData> data = DataLoader.LoadData(blackFolder, whiteFolder, mode: DataLoadMode.Both);
        var config = new TrainingConfig
        {
            BlackFolder = blackFolder,
            WhiteFolder = whiteFolder,
            NumberOfIterations = 60,
            FlashNumberOfIterations = 60,
            ModelPath = Path.Combine(benchmarkRoot, "Xdows-Model.zip"),
            OnnxPath = Path.Combine(benchmarkRoot, "Xdows-Model.onnx"),
            FlashModelPath = Path.Combine(benchmarkRoot, "Xdows-Model-Flash.zip"),
            FlashOnnxPath = Path.Combine(benchmarkRoot, "Xdows-Model-Flash.onnx")
        };

        var trainer = new ModelTrainer(config);
        var stopwatch = Stopwatch.StartNew();
        trainer.TrainModel(data);
        double standardSeconds = stopwatch.Elapsed.TotalSeconds;
        stopwatch.Restart();
        trainer.TrainFlashModel(data);
        double flashSeconds = stopwatch.Elapsed.TotalSeconds;

        Console.WriteLine(
            $"BENCHMARK StandardTrain samples={data.Count} standard={standardSeconds:F3}s flash={flashSeconds:F3}s " +
            $"standardOnnx={Sha256OfFile(config.OnnxPath)} flashOnnx={Sha256OfFile(config.FlashOnnxPath)}");
    }
    finally
    {
        Directory.Delete(benchmarkRoot, recursive: true);
    }
}

static string Sha256OfFile(string path)
{
    using System.Security.Cryptography.SHA256 sha = System.Security.Cryptography.SHA256.Create();
    using FileStream stream = File.OpenRead(path);
    return Convert.ToHexString(sha.ComputeHash(stream))[..16];
}

static void RunThresholdSweepBenchmark(int rowCount)
{
    var random = new Random(43846);
    var rows = new List<ThresholdEvaluationRow>(rowCount);
    for (int index = 0; index < rowCount; index++)
    {
        bool label = (index & 1) == 0;
        rows.Add(new ThresholdEvaluationRow
        {
            Label = label,
            Probability = (float)Math.Clamp(random.NextDouble() + (label ? 0.15 : -0.15), 0, 1)
        });
    }

    var stopwatch = Stopwatch.StartNew();
    (double threshold, ThresholdMetrics metrics) best = ModelTrainer.FindBestThreshold(rows);
    stopwatch.Stop();

    var exhaustiveStopwatch = Stopwatch.StartNew();
    double exhaustiveBestThreshold = 50;
    ThresholdMetrics? exhaustiveBestMetrics = null;
    for (double threshold = 50; threshold <= 99.9; threshold += 0.1)
    {
        ThresholdMetrics metrics = ComputeThresholdMetricsExhaustively(rows, threshold);
        if (exhaustiveBestMetrics == null || metrics.F1Score > exhaustiveBestMetrics.F1Score + 0.000001)
        {
            exhaustiveBestThreshold = threshold;
            exhaustiveBestMetrics = metrics;
        }
    }
    exhaustiveStopwatch.Stop();

    Console.WriteLine(
        $"BENCHMARK ThresholdSweep rows={rowCount} total={stopwatch.Elapsed.TotalSeconds:F3}s " +
        $"exhaustive={exhaustiveStopwatch.Elapsed.TotalSeconds:F3}s " +
        $"bestThreshold={best.threshold:F1} f1={best.metrics.F1Score:F8} " +
        $"exhaustiveBestThreshold={exhaustiveBestThreshold:F1}");
}

static void RunProPreparationBenchmark(int sampleCountPerClass, string sourceBlack, string sourceWhite)
{
    string benchmarkRoot = Path.Combine(Path.GetTempPath(), $"xdows-model-pro-benchmark-{Guid.NewGuid():N}");
    string blackFolder = Path.Combine(benchmarkRoot, "Black");
    string whiteFolder = Path.Combine(benchmarkRoot, "White");
    Directory.CreateDirectory(blackFolder);
    Directory.CreateDirectory(whiteFolder);

    try
    {
        CopySamples(sourceBlack, blackFolder, sampleCountPerClass, skipCount: 0);
        CopySamples(sourceWhite, whiteFolder, sampleCountPerClass, skipCount: sampleCountPerClass);

        var stopwatch = Stopwatch.StartNew();
        List<FileData> data = DataLoader.LoadData(blackFolder, whiteFolder, mode: DataLoadMode.ProOnly);
        ProFeatureCache cache = ProFeatureCache.Build(data);
        stopwatch.Stop();

        Console.WriteLine(
            $"BENCHMARK ProPrepare samples={data.Count} total={stopwatch.Elapsed.TotalSeconds:F3}s " +
            $"cache={cache.Elapsed.TotalSeconds:F3}s failed={cache.FailedCount}");
    }
    finally
    {
        Directory.Delete(benchmarkRoot, recursive: true);
    }
}

static void CopySamples(string sourceFolder, string destinationFolder, int count, int skipCount)
{
    int index = 0;
    foreach (string sourcePath in Directory.EnumerateFiles(sourceFolder).Order().Skip(skipCount).Take(count))
    {
        string destinationPath = Path.Combine(destinationFolder, $"{index++:D6}-{Path.GetFileName(sourcePath)}");
        File.Copy(sourcePath, destinationPath);
    }
}

static void RunProTrainingBenchmark(int sampleCount, int parallelBranches, int iterations)
{
    var random = new Random(43846);
    var samples = new List<ProStackingSample>(sampleCount);
    for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++)
    {
        bool label = (sampleIndex & 1) == 0;
        var features = new float[FeatureSchema.ProHybridFeatureCount];
        for (int featureIndex = 0; featureIndex < features.Length; featureIndex++)
            features[featureIndex] = (float)(random.NextDouble() + (label ? 0.05 : 0));
        samples.Add(new ProStackingSample(features, label));
    }

    var config = new TrainingConfig
    {
        ProNumberOfIterations = iterations,
        ProNumberOfLeaves = 31,
        ProMinimumExampleCountPerLeaf = 10,
        ProMaxParallelBranches = parallelBranches
    };
    var stopwatch = Stopwatch.StartNew();
    ProStackingTrainingResult result = new ProStackingTrainer(
        new MLContext(seed: config.RandomSeed),
        config,
        new ProGbdtLearner()).Train(samples);
    stopwatch.Stop();
    Console.WriteLine(
        $"BENCHMARK ProTrain samples={sampleCount} iterations={config.ProNumberOfIterations} " +
        $"parallelBranches={parallelBranches} total={stopwatch.Elapsed.TotalSeconds:F3}s " +
        $"testAuc={result.Evaluation.TestAuc:F8} trainAuc={result.Evaluation.TrainAuc:F8}");
}
