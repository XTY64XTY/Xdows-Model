using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.ML;
using Microsoft.ML.OnnxRuntime;
using Xdows_Model_Config;
using Xdows_Model_Invoker;
using Xdows_Model_Maker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// D4/D5/D6/D10 训练管线回归与基线采集工具：用固定的临时 PE 数据集分别跑独立训练与
/// train-all 单遍特征提取，输出 ONNX 哈希用于改动前后对比；并检查 Pro OOF 产物与分支报告。
/// </summary>
internal static class TrainingPipelineWorkTests
{
    internal sealed record PipelineWorkingSet(
        string Root,
        string BlackFolder,
        string WhiteFolder,
        string FeatureFolder,
        string OutputDirectory,
        List<FileData> Data,
        TrainingConfig Config);

    internal static PipelineWorkingSet PrepareWorkingSet()
    {
        // 固定目录名，确保改动前后使用完全相同的源文件路径与数据顺序。
        string root = Path.Combine(Path.GetTempPath(), "xdows-pipeline-work");
        if (Directory.Exists(root))
            Directory.Delete(root, recursive: true);
        string blackFolder = Path.Combine(root, "Black");
        string whiteFolder = Path.Combine(root, "White");
        string featureFolder = Path.Combine(root, "Feature");
        string outputDirectory = Path.Combine(root, "out");
        Directory.CreateDirectory(blackFolder);
        Directory.CreateDirectory(whiteFolder);
        Directory.CreateDirectory(outputDirectory);

        var candidates = new List<(string Name, string Path, long Length)>();
        foreach (string path in Directory.EnumerateFiles(Environment.SystemDirectory))
        {
            string extension = Path.GetExtension(path);
            if (!extension.Equals(".dll", StringComparison.OrdinalIgnoreCase) &&
                !extension.Equals(".exe", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            var info = new FileInfo(path);
            if (info.Length < 8 * 1024 || info.Length > 2 * 1024 * 1024)
                continue;
            candidates.Add((info.Name, path, info.Length));
        }
        candidates.Sort((left, right) => StringComparer.OrdinalIgnoreCase.Compare(left.Name, right.Name));
        if (candidates.Count < 40)
            throw new InvalidOperationException("系统目录里可用的小型 PE 文件不足 40 个。");

        var data = new List<FileData>();
        for (int index = 0; index < 20; index++)
        {
            string blackTarget = Path.Combine(blackFolder, $"b-{index:D3}-{candidates[index].Name}");
            File.Copy(candidates[index].Path, blackTarget);
            data.Add(new FileData { FilePath = blackTarget, Label = true });

            string whiteTarget = Path.Combine(whiteFolder, $"w-{index:D3}-{candidates[index + 20].Name}");
            File.Copy(candidates[index + 20].Path, whiteTarget);
            data.Add(new FileData { FilePath = whiteTarget, Label = false });
        }

        var config = new TrainingConfig
        {
            BlackFolder = blackFolder,
            WhiteFolder = whiteFolder,
            FeatureCacheFolder = featureFolder,
            ModelPath = Path.Combine(outputDirectory, "Xdows-Model.zip"),
            OnnxPath = Path.Combine(outputDirectory, "Xdows-Model.onnx"),
            FlashModelPath = Path.Combine(outputDirectory, "Xdows-Model-Flash.zip"),
            FlashOnnxPath = Path.Combine(outputDirectory, "Xdows-Model-Flash.onnx"),
            ProModelPath = Path.Combine(outputDirectory, "Xdows-Model-Pro.zip"),
            ProOnnxPath = Path.Combine(outputDirectory, "Xdows-Model-Pro.onnx"),
            NumberOfIterations = 4,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 3,
            StandardMaximumTreeDepth = 4,
            FlashNumberOfIterations = 4,
            FlashNumberOfLeaves = 7,
            FlashMinimumExampleCountPerLeaf = 3,
            FlashMaximumTreeDepth = 4,
            ProNumberOfIterations = 8,
            ProNumberOfLeaves = 7,
            ProMinimumExampleCountPerLeaf = 3,
            ProMaximumTreeDepth = 4,
            TrainingThreadCount = 1
        };

        return new PipelineWorkingSet(root, blackFolder, whiteFolder, featureFolder, outputDirectory, data, config);
    }

    internal static List<string> TrainSequential(PipelineWorkingSet workingSet)
    {
        var trainer = new ModelTrainer(workingSet.Config);
        trainer.TrainModel(workingSet.Data);
        trainer.TrainFlashModel(workingSet.Data);
        trainer.TrainProModel(workingSet.Data);
        return HashOnnxArtifacts(workingSet.OutputDirectory);
    }

    internal static List<string> HashOnnxArtifacts(string directory)
    {
        var lines = new List<string>();
        foreach (string path in Directory.EnumerateFiles(directory, "*.onnx").OrderBy(File => File, StringComparer.OrdinalIgnoreCase))
        {
            using FileStream stream = File.OpenRead(path);
            string hash = Convert.ToHexString(SHA256.HashData(stream));
            lines.Add($"{Path.GetFileName(path)} {hash}");
        }
        return lines;
    }

    public static void CaptureBaseline(string? outputFile)
    {
        PipelineWorkingSet workingSet = PrepareWorkingSet();
        try
        {
            List<string> lines = TrainSequential(workingSet);
            if (string.IsNullOrWhiteSpace(outputFile))
            {
                foreach (string line in lines)
                    Console.WriteLine("BASELINE " + line);
            }
            else
            {
                File.WriteAllLines(outputFile, lines, new UTF8Encoding(false));
                Console.WriteLine($"BASELINE 已写入 {outputFile}（{lines.Count} 个 ONNX）");
            }
        }
        finally
        {
            TryDeleteDirectory(workingSet.Root);
        }
    }

    /// <summary>
    /// 验证 train-all 单遍特征提取：与独立训练基线逐文件比对 ONNX 哈希，确认只生成 Pro 缓存，
    /// 并检查 D6 的 OOF 产物、分支健康报告以及用持久化矩阵重拟合融合 LR 的一致性。
    /// </summary>
    public static void VerifyTrainingPipeline(string baselineFile)
    {
        string[] expectedLines = File.ReadAllLines(baselineFile)
            .Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => line.Trim())
            .ToArray();
        if (expectedLines.Length == 0)
            throw new InvalidOperationException($"基线哈希文件为空：{baselineFile}");

        PipelineWorkingSet workingSet = PrepareWorkingSet();
        (uint, uint, uint, uint) fusionRandomState = (0, 0, 0, 0);
        try
        {
            var trainer = new ModelTrainer(workingSet.Config);
            trainer.EnableSharedProFeatureSource();
            ProStackingTrainer.BeforeFusionFit = context => fusionRandomState = CaptureHostRandom(context);
            string log;
            try
            {
                log = CaptureConsole(() =>
                {
                    if (trainer.TrainModel(workingSet.Data) == null ||
                        trainer.TrainFlashModel(workingSet.Data) == null ||
                        trainer.TrainProModel(workingSet.Data) == null)
                    {
                        throw new InvalidOperationException("train-all 单遍训练没有产出全部模型。");
                    }
                });
            }
            finally
            {
                ProStackingTrainer.BeforeFusionFit = null;
            }
            File.WriteAllText(Path.Combine(workingSet.Root, "train-all.log"), log, new UTF8Encoding(false));

            if (CountOccurrences(log, "Pro 特征缓存（单遍提取）") != 1)
                throw new InvalidOperationException("单遍特征提取没有恰好执行一次 Pro 特征缓存构建。");
            if (!log.Contains("Standard 特征缓存：由 Pro 特征切片派生（Standard）", StringComparison.Ordinal) ||
                !log.Contains("Flash 特征缓存：由 Pro 特征切片派生（Flash）", StringComparison.Ordinal))
            {
                throw new InvalidOperationException("Standard / Flash 没有从 Pro 特征切片派生。");
            }

            if (!Directory.Exists(Path.Combine(workingSet.FeatureFolder, "data", "Pro")))
                throw new InvalidOperationException("单遍特征提取后缺少 Pro 特征缓存。");
            if (Directory.Exists(Path.Combine(workingSet.FeatureFolder, "data", "Standard")) ||
                Directory.Exists(Path.Combine(workingSet.FeatureFolder, "data", "Flash")))
            {
                throw new InvalidOperationException("train-all 单遍特征提取仍然写了 Standard / Flash 独立缓存。");
            }

            List<string> actualLines = HashOnnxArtifacts(workingSet.OutputDirectory);
            var expected = expectedLines.ToHashSet(StringComparer.OrdinalIgnoreCase);
            var actual = actualLines.ToHashSet(StringComparer.OrdinalIgnoreCase);
            if (!expected.SetEquals(actual))
            {
                string missing = string.Join("; ", expected.Except(actual));
                string extra = string.Join("; ", actual.Except(expected));
                throw new InvalidOperationException($"train-all 产物与独立训练基线不一致。缺失/不同: {missing}；多余: {extra}");
            }
            Console.WriteLine($"PASS: train-all 单遍特征提取产出 {actualLines.Count} 个与独立训练基线 SHA-256 完全一致的 ONNX。");

            VerifyD6Artifacts(workingSet, fusionRandomState);
            TryDeleteDirectory(workingSet.Root);
        }
        finally
        {
            ProStackingTrainer.BeforeFusionFit = null;
            TryDeleteDirectory(workingSet.Root);
        }
    }

    private static void VerifyD6Artifacts(PipelineWorkingSet workingSet, (uint Z1, uint Z2, uint Z3, uint Z4) fusionRandomState)
    {
        string directory = Path.Combine(workingSet.OutputDirectory, ProOofArtifact.DirectoryName);
        string oofPath = Path.Combine(directory, ProOofArtifact.OofMatrixFileName);
        string testPath = Path.Combine(directory, ProOofArtifact.TestScoresFileName);
        string hashPath = Path.Combine(directory, ProOofArtifact.SampleHashesFileName);
        string healthPath = Path.Combine(directory, ProOofArtifact.BranchHealthFileName);
        foreach (string path in new[] { oofPath, testPath, hashPath, healthPath })
        {
            if (!File.Exists(path))
                throw new InvalidOperationException($"缺少 Pro OOF 产物：{path}");
        }

        List<ProFusionTrainingData> oofRows = ProOofArtifact.ReadMatrix(oofPath);
        List<ProFusionTrainingData> testRows = ProOofArtifact.ReadMatrix(testPath);
        if (oofRows.Count == 0 || testRows.Count == 0)
            throw new InvalidOperationException("Pro OOF 或测试集分数矩阵为空。");

        string[] hashLines = File.ReadAllLines(hashPath);
        if (hashLines.Length != 1 + oofRows.Count + testRows.Count)
            throw new InvalidOperationException($"样本哈希行数 {hashLines.Length} 与矩阵行数不一致。");
        for (int row = 0; row < oofRows.Count; row++)
        {
            string[] fields = hashLines[1 + row].Split('\t');
            if (fields.Length != 4 || fields[0] != "oof" || fields[1] != row.ToString(CultureInfo.InvariantCulture) ||
                fields[2] != (oofRows[row].Label ? "1" : "0") || fields[3].Length != 64)
            {
                throw new InvalidOperationException($"第 {row} 行 OOF 样本哈希记录无效：{hashLines[1 + row]}");
            }
        }
        for (int row = 0; row < testRows.Count; row++)
        {
            string[] fields = hashLines[1 + oofRows.Count + row].Split('\t');
            if (fields.Length != 4 || fields[0] != "test" || fields[1] != row.ToString(CultureInfo.InvariantCulture) ||
                fields[2] != (testRows[row].Label ? "1" : "0") || fields[3].Length != 64)
            {
                throw new InvalidOperationException($"第 {row} 行测试集样本哈希记录无效：{hashLines[1 + oofRows.Count + row]}");
            }
        }

        using JsonDocument healthDocument = JsonDocument.Parse(File.ReadAllText(healthPath));
        JsonElement healthRoot = healthDocument.RootElement;
        int branchCount = FeatureSchema.ProFusionFeatureCount;
        if (healthRoot.GetProperty("Branches").GetArrayLength() != branchCount ||
            healthRoot.GetProperty("RankCorrelation").GetArrayLength() != branchCount ||
            healthRoot.GetProperty("LeaveOneOutFusion").GetArrayLength() != branchCount ||
            healthRoot.GetProperty("FusionWeights").GetArrayLength() != branchCount)
        {
            throw new InvalidOperationException("分支健康报告的字段数量与 5 个分支不一致。");
        }
        foreach (JsonElement row in healthRoot.GetProperty("RankCorrelation").EnumerateArray())
        {
            if (row.GetArrayLength() != branchCount)
                throw new InvalidOperationException("分支秩相关矩阵不是 5×5。");
        }
        foreach (JsonElement branch in healthRoot.GetProperty("Branches").EnumerateArray())
        {
            if (!branch.TryGetProperty("Auc", out _) || !branch.TryGetProperty("TprAtTargetFpr", out _) ||
                !branch.TryGetProperty("OofAuc", out _) || !branch.TryGetProperty("OofTprAtTargetFpr", out _))
            {
                throw new InvalidOperationException("分支健康报告缺少 AUC / TPR@FPR 字段。");
            }
        }

        using JsonDocument reportDocument = JsonDocument.Parse(
            File.ReadAllText(Path.Combine(workingSet.OutputDirectory, "Xdows-Model-Pro.evaluation.json")));
        if (!reportDocument.RootElement.TryGetProperty("BranchHealth", out _))
            throw new InvalidOperationException("Pro 评估报告没有包含 BranchHealth。");

        // 从持久化的 OOF 矩阵重新拟合融合 LR（恢复拟合前的随机源状态以抵消 SDCA Shuffle 的
        // 状态依赖），并与导出的融合 ONNX 预测逐行比对。
        var refitContext = new MLContext(seed: workingSet.Config.RandomSeed);
        IDataView refitTrainView = refitContext.Data.LoadFromEnumerable(oofRows);
        RestoreHostRandom(refitContext, fusionRandomState);
        var refitPipeline = refitContext.BinaryClassification.Trainers.SdcaLogisticRegression(
            labelColumnName: nameof(ProFusionTrainingData.Label),
            featureColumnName: nameof(ProFusionTrainingData.Features));
        ITransformer refitModel = refitPipeline.Fit(refitTrainView);
        (float[] refitWeights, float refitBias) = ProBranchHealth.ExtractFusionParameters(refitModel);
        float[] recordedWeights = healthRoot.GetProperty("FusionWeights")
            .EnumerateArray().Select(item => item.GetSingle()).ToArray();
        float recordedBias = healthRoot.GetProperty("FusionBias").GetSingle();
        double maxWeightDelta = 0;
        for (int feature = 0; feature < branchCount; feature++)
            maxWeightDelta = Math.Max(maxWeightDelta, Math.Abs(refitWeights[feature] - recordedWeights[feature]));
        maxWeightDelta = Math.Max(maxWeightDelta, Math.Abs(refitBias - recordedBias));
        if (maxWeightDelta > 1e-6)
            throw new InvalidOperationException($"持久化矩阵重拟合的融合系数与原模型不一致，最大偏差 {maxWeightDelta:G6}。");

        using var fusionSession = new InferenceSession(
            Path.Combine(workingSet.OutputDirectory, "Xdows-Model-Pro.onnx"),
            ModelInvoker.CreateSessionOptions());
        using var refitEngine = refitContext.Model.CreatePredictionEngine<ProFusionTrainingData, BinaryModelPrediction>(refitModel);
        double maxProbabilityDelta = 0;
        foreach (ProFusionTrainingData row in testRows)
        {
            float onnxProbability = ModelInvoker.RunProbability(fusionSession, row.Features, branchCount) / 100f;
            float refitProbability = refitEngine.Predict(row).Probability;
            maxProbabilityDelta = Math.Max(maxProbabilityDelta, Math.Abs(onnxProbability - refitProbability));
        }
        if (maxProbabilityDelta > 1e-4)
            throw new InvalidOperationException($"持久化矩阵重拟合模型与导出 ONNX 的融合概率不一致，最大偏差 {maxProbabilityDelta:G6}。");
        Console.WriteLine(
            $"PASS: Pro OOF 产物落盘完整；持久化矩阵重拟合融合系数（最大偏差 {maxWeightDelta:G3}）" +
            $"与导出 ONNX 概率（最大偏差 {maxProbabilityDelta:G3}）一致。");
    }

    public static void RunDefaultChecks(string blackPeSamplePath, string whitePeSamplePath)
    {
        AssertSliceMatchesStandalone(blackPeSamplePath, whitePeSamplePath);
        AssertBranchQueueOrderAndDeterminism();
        AssertOofArtifactsAndHealth();
        AssertCacheKeyRevisionAndLegacyCompatibility(blackPeSamplePath, whitePeSamplePath);
        AssertStandardSkipsMissingFeatures(blackPeSamplePath, whitePeSamplePath);
    }

    internal static void CheckStandardSkipsMissingFeatures(string blackPeSamplePath, string whitePeSamplePath)
    {
        AssertStandardSkipsMissingFeatures(blackPeSamplePath, whitePeSamplePath);
    }

    private static void AssertStandardSkipsMissingFeatures(string blackPeSamplePath, string whitePeSamplePath)
    {
        string root = Path.Combine(Path.GetTempPath(), "xdows-standard-missing-feature-check");
        TryDeleteDirectory(root);
        string cache = Path.Combine(root, "cache");
        string output = Path.Combine(root, "out");
        Directory.CreateDirectory(cache);
        Directory.CreateDirectory(output);
        try
        {
            var data = new List<FileData>
            {
                new() { FilePath = blackPeSamplePath, Label = true },
                new() { FilePath = blackPeSamplePath, Label = true },
                new() { FilePath = whitePeSamplePath, Label = false },
                new() { FilePath = whitePeSamplePath, Label = false },
                new() { FilePath = Path.Combine(root, "missing-black.exe"), Label = true },
                new() { FilePath = Path.Combine(root, "missing-white.exe"), Label = false }
            };
            var config = new TrainingConfig
            {
                FeatureCacheFolder = cache,
                ModelPath = Path.Combine(output, "Xdows-Model.zip"),
                OnnxPath = Path.Combine(output, "Xdows-Model.onnx"),
                NumberOfIterations = 2,
                NumberOfLeaves = 5,
                MinimumExampleCountPerLeaf = 1,
                StandardMaximumTreeDepth = 3,
                TrainingThreadCount = 1
            };
            string log = CaptureConsole(() =>
            {
                var trainer = new ModelTrainer(config);
                trainer.TrainCore(data, config.ModelPath, config.OnnxPath, flash: false);
            });
            if (!log.Contains("有效训练数据：2 个", StringComparison.Ordinal) ||
                !log.Contains("警告：2 个文件特征为空（提取失败或缺失），已跳过（黑 1，白 1）", StringComparison.Ordinal))
            {
                throw new InvalidOperationException("Standard 路径未跳过两个缓存缺失样本，或按标签计数错误。\n" + log);
            }
            Console.WriteLine("PASS: Standard skips missing cached features and reports black/white failure counts.");
        }
        finally
        {
            TryDeleteDirectory(root);
        }
    }

    private static void AssertSliceMatchesStandalone(string blackPeSamplePath, string whitePeSamplePath)
    {
        foreach (string samplePath in new[] { blackPeSamplePath, whitePeSamplePath })
        {
            byte[] bytes = File.ReadAllBytes(samplePath);
            float[] standard = FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            float[] flash = FlashFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            float[] pro = ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            AssertBitEqual(ProBranches.Extract(pro, ProBranch.Standard), standard, $"Standard 切片 vs 独立提取 ({Path.GetFileName(samplePath)})");
            AssertBitEqual(ProBranches.Extract(pro, ProBranch.Flash), flash, $"Flash 切片 vs 独立提取 ({Path.GetFileName(samplePath)})");
        }
        Console.WriteLine("PASS: Pro 混合特征中的 Standard / Flash 切片与独立提取器逐位一致。");
    }

    private static void AssertBitEqual(float[] actual, float[] expected, string scenario)
    {
        if (actual.Length != expected.Length)
            throw new InvalidOperationException($"{scenario}：长度不一致 {actual.Length} vs {expected.Length}。");
        for (int index = 0; index < actual.Length; index++)
        {
            if (BitConverter.SingleToInt32Bits(actual[index]) != BitConverter.SingleToInt32Bits(expected[index]))
                throw new InvalidOperationException($"{scenario}：第 {index} 维不一致 {actual[index]:R} vs {expected[index]:R}。");
        }
    }

    private static void AssertBranchQueueOrderAndDeterminism()
    {
        ProBranch[] expectedOrder =
        [
            ProBranch.ImportBehavior,
            ProBranch.Standard,
            ProBranch.RawStat,
            ProBranch.Structural,
            ProBranch.Flash
        ];
        if (!ProStackingTrainer.OrderedBranchesByExpectedCost.SequenceEqual(expectedOrder))
            throw new InvalidOperationException("Pro 分支拟合队列不是按期望耗时从高到低排列。");

        var random = new Random(43846);
        var samples = new List<ProStackingSample>(60);
        for (int index = 0; index < 60; index++)
        {
            bool label = (index & 1) == 0;
            var features = new float[FeatureSchema.ProHybridFeatureCount];
            for (int featureIndex = 0; featureIndex < features.Length; featureIndex++)
                features[featureIndex] = (float)(random.NextDouble() + (label ? 0.05 : 0));
            samples.Add(new ProStackingSample(features, label));
        }
        var config = new TrainingConfig
        {
            ProNumberOfIterations = 2,
            ProNumberOfLeaves = 5,
            ProMinimumExampleCountPerLeaf = 5,
            ProMaximumTreeDepth = 3,
            ProMaxParallelBranches = 3
        };
        int[] indices = Enumerable.Range(0, samples.Count).ToArray();
        string log = CaptureConsole(() =>
        {
            var trainer = new ProStackingTrainer(new MLContext(seed: config.RandomSeed), config, new ProGbdtLearner());
            IReadOnlyList<ProBranchModel> serial = trainer.TrainBranches(samples, indices, 1, 1);
            IReadOnlyList<ProBranchModel> parallel = trainer.TrainBranches(samples, indices, 3, 1);
            List<ProFusionTrainingData> serialScores = trainer.ScoreSamples(samples, indices.Take(20).ToArray(), serial, maxWorkerCount: 1);
            List<ProFusionTrainingData> parallelScores = trainer.ScoreSamples(samples, indices.Take(20).ToArray(), parallel, maxWorkerCount: 1);
            for (int row = 0; row < serialScores.Count; row++)
            {
                if (serialScores[row].Label != parallelScores[row].Label)
                    throw new InvalidOperationException("并行分支队列改变了评分标签。");
                AssertBitEqual(parallelScores[row].Features, serialScores[row].Features, $"并行分支队列第 {row} 行评分");
            }
        });
        foreach (ProBranch branch in expectedOrder)
        {
            if (!log.Contains($"分支拟合 [分支] {branch}：", StringComparison.Ordinal))
                throw new InvalidOperationException($"分支拟合日志缺少 {branch} 的分段计时。");
        }
        Console.WriteLine("PASS: Pro 分支队列按期望耗时降序调度，分段计时完整且并行与串行结果逐位一致。");
    }

    private static void AssertOofArtifactsAndHealth()
    {
        // 指标函数自身的已知值校验：AUC=0.75，TPR@FPR=0 为 0.5，TPR@FPR=0.5 为 1。
        float[] sampleScores = [0.1f, 0.4f, 0.35f, 0.8f];
        bool[] sampleLabels = [false, false, true, true];
        if (Math.Abs(ProBranchHealth.ComputeAuc(sampleScores, sampleLabels) - 0.75) > 1e-9)
            throw new InvalidOperationException("AUC 已知样本计算错误。");
        if (Math.Abs(ProBranchHealth.ComputeTprAtFpr(sampleScores, sampleLabels, 0) - 0.5) > 1e-9 ||
            Math.Abs(ProBranchHealth.ComputeTprAtFpr(sampleScores, sampleLabels, 0.5) - 1.0) > 1e-9)
        {
            throw new InvalidOperationException("TPR@FPR 已知样本计算错误。");
        }
        if (Math.Abs(ProBranchHealth.ComputeSpearman(sampleScores, sampleScores)!.Value - 1.0) > 1e-9 ||
            Math.Abs(ProBranchHealth.ComputeSpearman(sampleScores, sampleScores.Reverse().ToArray())!.Value + 1.0) > 1e-9)
        {
            throw new InvalidOperationException("Spearman 秩相关已知样本计算错误。");
        }

        var random = new Random(43846);
        const int sampleCount = 70;
        var samples = new List<ProStackingSample>(sampleCount);
        for (int index = 0; index < sampleCount; index++)
        {
            bool label = (index & 1) == 0;
            var features = new float[FeatureSchema.ProHybridFeatureCount];
            for (int featureIndex = 0; featureIndex < features.Length; featureIndex++)
                features[featureIndex] = (float)(random.NextDouble() + (label ? 0.05 : 0));
            string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes($"sample-{index}")));
            samples.Add(new ProStackingSample(features, label) { ContentHash = hash });
        }
        var config = new TrainingConfig
        {
            ProNumberOfIterations = 1,
            ProNumberOfLeaves = 5,
            ProMinimumExampleCountPerLeaf = 5,
            ProMaximumTreeDepth = 3,
            ProMaxParallelBranches = 2,
            TrainingThreadCount = 2
        };
        ProStackingTrainingResult result = new ProStackingTrainer(
            new MLContext(seed: config.RandomSeed),
            config,
            new ProGbdtLearner()).Train(samples);

        string root = Path.Combine(Path.GetTempPath(), $"xdows-oof-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            string modelPath = Path.Combine(root, "Xdows-Model-Pro.zip");
            string directory = result.SaveOofArtifacts(modelPath);
            if (directory != Path.Combine(root, ProOofArtifact.DirectoryName))
                throw new InvalidOperationException($"Pro OOF 产物目录错误：{directory}");
            if (TrainingOutputCopier.EnumerateOnnxFileNames().Any(name => name.Contains(ProOofArtifact.DirectoryName, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException("pro-oof 子目录不应进入产物复制清单。");

            string oofPath = Path.Combine(directory, ProOofArtifact.OofMatrixFileName);
            string testPath = Path.Combine(directory, ProOofArtifact.TestScoresFileName);
            string hashPath = Path.Combine(directory, ProOofArtifact.SampleHashesFileName);
            string healthPath = Path.Combine(directory, ProOofArtifact.BranchHealthFileName);
            List<ProFusionTrainingData> oofRows = ProOofArtifact.ReadMatrix(oofPath);
            List<ProFusionTrainingData> testRows = ProOofArtifact.ReadMatrix(testPath);
            if (oofRows.Count != result.OofRows.Count || testRows.Count != result.TestRows.Count)
                throw new InvalidOperationException("持久化 OOF / 测试集矩阵行数与训练结果不一致。");
            for (int row = 0; row < oofRows.Count; row++)
            {
                if (oofRows[row].Label != result.OofRows[row].Label)
                    throw new InvalidOperationException($"OOF 第 {row} 行标签不一致。");
                AssertBitEqual(oofRows[row].Features, result.OofRows[row].Features, $"OOF 第 {row} 行分数");
            }
            for (int row = 0; row < testRows.Count; row++)
            {
                if (testRows[row].Label != result.TestRows[row].Label)
                    throw new InvalidOperationException($"测试集第 {row} 行标签不一致。");
                AssertBitEqual(testRows[row].Features, result.TestRows[row].Features, $"测试集第 {row} 行分数");
            }

            string[] hashLines = File.ReadAllLines(hashPath);
            if (hashLines.Length != 1 + oofRows.Count + testRows.Count || hashLines[0] != "split\trow\tlabel\tcontent_sha256")
                throw new InvalidOperationException("样本哈希 TSV 的结构或行数错误。");
            for (int row = 0; row < oofRows.Count; row++)
            {
                string[] fields = hashLines[1 + row].Split('\t');
                if (fields.Length != 4 || fields[0] != "oof" || fields[2] != (oofRows[row].Label ? "1" : "0") ||
                    fields[3] != result.OofHashes[row])
                {
                    throw new InvalidOperationException($"OOF 第 {row} 行样本哈希不一致。");
                }
            }
            for (int row = 0; row < testRows.Count; row++)
            {
                string[] fields = hashLines[1 + oofRows.Count + row].Split('\t');
                if (fields.Length != 4 || fields[0] != "test" || fields[2] != (testRows[row].Label ? "1" : "0") ||
                    fields[3] != result.TestHashes[row])
                {
                    throw new InvalidOperationException($"测试集第 {row} 行样本哈希不一致。");
                }
            }

            using JsonDocument health = JsonDocument.Parse(File.ReadAllText(healthPath));
            JsonElement rootElement = health.RootElement;
            if (rootElement.GetProperty("Branches").GetArrayLength() != FeatureSchema.ProFusionFeatureCount ||
                rootElement.GetProperty("RankCorrelation").GetArrayLength() != FeatureSchema.ProFusionFeatureCount ||
                rootElement.GetProperty("LeaveOneOutFusion").GetArrayLength() != FeatureSchema.ProFusionFeatureCount ||
                rootElement.GetProperty("FusionWeights").GetArrayLength() != FeatureSchema.ProFusionFeatureCount)
            {
                throw new InvalidOperationException("分支健康报告字段数量错误。");
            }
            if (result.Health.Branches.Count != FeatureSchema.ProFusionFeatureCount ||
                result.Health.LeaveOneOutFusion.Count != FeatureSchema.ProFusionFeatureCount ||
                result.Health.FusionWeights.Count != FeatureSchema.ProFusionFeatureCount ||
                result.Health.Branches.Any(metric => !double.IsFinite(metric.Auc) || !double.IsFinite(metric.TprAtTargetFpr)))
            {
                throw new InvalidOperationException("分支健康报告内容无效。");
            }
        }
        finally
        {
            TryDeleteDirectory(root);
        }
        Console.WriteLine("PASS: Pro OOF 矩阵、测试集分数、样本哈希与分支健康报告完整落盘，指标计算正确。");
    }

    private static void AssertCacheKeyRevisionAndLegacyCompatibility(string blackPeSamplePath, string whitePeSamplePath)
    {
        if (FeatureSchema.ExtractorRevision != 1)
            throw new InvalidOperationException($"特征提取器基线修订号应为 1，实际 {FeatureSchema.ExtractorRevision}。");
        if (FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Flash, 66) != "flash:4:66" ||
            FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Standard, 299) != "standard:3:299" ||
            FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Pro, 5141) != ProBranches.ComputeFeatureLayoutHash())
        {
            throw new InvalidOperationException("基线提取器修订号 1 的缓存键没有保持旧的键格式。");
        }
        if (FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Flash, 66, 2) != "flash:4:66:r2" ||
            FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Standard, 299, 2) != "standard:3:299:r2" ||
            FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Pro, 5141, 2) != ProBranches.ComputeFeatureLayoutHash() + ":r2")
        {
            throw new InvalidOperationException("提取器修订号变化没有改变缓存键。");
        }
        try
        {
            FeatureCacheStore.ResolveLayoutHash(FeatureCacheModelType.Flash, 66, 0);
            throw new InvalidOperationException("非正提取器修订号应被拒绝。");
        }
        catch (ArgumentOutOfRangeException)
        {
        }

        string root = Path.Combine(Path.GetTempPath(), $"xdows-cache-key-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            var files = new List<FileData>
            {
                new() { FilePath = blackPeSamplePath, Label = true },
                new() { FilePath = whitePeSamplePath, Label = false }
            };
            var store = new FeatureCacheStore(root);
            float[] FlashExtractor(byte[] bytes) => FlashFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            ModelFeatureCacheResult first = store.LoadOrExtract(FeatureCacheModelType.Flash, files, FlashExtractor);
            if (first.ExtractedCount != 2 || first.ReusedCount != 0 || first.FailedCount != 0)
                throw new InvalidOperationException("Flash 新缓存提取结果错误。");
            string indexPath = Path.Combine(root, "data", "Flash", "index.json");
            using (JsonDocument indexDocument = JsonDocument.Parse(File.ReadAllText(indexPath)))
            {
                if (indexDocument.RootElement.GetProperty("LayoutHash").GetString() != "flash:4:66" ||
                    indexDocument.RootElement.GetProperty("ExtractorRevision").GetInt32() != FeatureSchema.ExtractorRevision)
                {
                    throw new InvalidOperationException("新写入的 Flash 缓存索引没有记录显式提取器修订号。");
                }
            }
            ModelFeatureCacheResult second = store.LoadOrExtract(FeatureCacheModelType.Flash, files, FlashExtractor);
            if (!second.CacheMatched || second.ReusedCount != 2 || second.ExtractedCount != 0)
                throw new InvalidOperationException("相同修订号的 Flash 缓存没有复用。");

            // 模拟引入 ExtractorRevision 字段前的旧 index.json：缺少该字段仍应命中。
            JsonObject legacyIndex = JsonNode.Parse(File.ReadAllText(indexPath))!.AsObject();
            legacyIndex.Remove("ExtractorRevision");
            File.WriteAllText(indexPath, legacyIndex.ToJsonString());
            ModelFeatureCacheResult legacy = store.LoadOrExtract(FeatureCacheModelType.Flash, files, FlashExtractor);
            if (!legacy.CacheMatched || legacy.ReusedCount != 2 || legacy.ExtractedCount != 0)
                throw new InvalidOperationException("旧版 Flash 缓存索引没有按基线修订号继续命中。");

            // 修订号不匹配：缓存必须失效并重新提取。
            JsonObject bumpedIndex = JsonNode.Parse(File.ReadAllText(indexPath))!.AsObject();
            bumpedIndex["ExtractorRevision"] = FeatureSchema.ExtractorRevision + 1;
            File.WriteAllText(indexPath, bumpedIndex.ToJsonString());
            ModelFeatureCacheResult bumped = store.LoadOrExtract(FeatureCacheModelType.Flash, files, FlashExtractor);
            if (bumped.CacheMatched || bumped.ExtractedCount != 2 || bumped.ReusedCount != 0)
                throw new InvalidOperationException("提取器修订号不匹配时缓存没有失效。");
        }
        finally
        {
            TryDeleteDirectory(root);
        }
        Console.WriteLine("PASS: 显式提取器修订号进入全部模型类型的缓存键，旧版 Flash 缓存继续命中，修订号变化时失效重提取。");
    }

    private static object GetHostRandom(MLContext context)
    {
        object env = typeof(MLContext).GetField("_env", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(context)
            ?? throw new InvalidOperationException("无法读取 MLContext 环境。");
        for (Type? type = env.GetType(); type != null && type != typeof(object); type = type.BaseType)
        {
            FieldInfo? randField = type.GetField("_rand", BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly);
            if (randField?.GetValue(env) is { } rand)
                return rand;
        }
        throw new InvalidOperationException("无法读取 MLContext 随机源。");
    }

    private static (uint Z1, uint Z2, uint Z3, uint Z4) CaptureHostRandom(MLContext context)
    {
        object rand = GetHostRandom(context);
        Type type = rand.GetType();
        uint Read(string name) => (uint)(type.GetField(name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)!.GetValue(rand)
            ?? throw new InvalidOperationException($"随机源字段 {name} 为空。"));
        return (Read("_z1"), Read("_z2"), Read("_z3"), Read("_z4"));
    }

    private static void RestoreHostRandom(MLContext context, (uint Z1, uint Z2, uint Z3, uint Z4) state)
    {
        if (state.Z1 == 0 && state.Z2 == 0 && state.Z3 == 0 && state.Z4 == 0)
            throw new InvalidOperationException("没有捕获到融合拟合前的随机源状态。");
        object rand = GetHostRandom(context);
        Type type = rand.GetType();
        void Write(string name, uint value) => type.GetField(name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)!.SetValue(rand, value);
        Write("_z1", state.Z1);
        Write("_z2", state.Z2);
        Write("_z3", state.Z3);
        Write("_z4", state.Z4);
    }

    private static string CaptureConsole(Action action)
    {
        TextWriter originalOut = Console.Out;
        var captured = new StringWriter();
        Console.SetOut(captured);
        try
        {
            action();
            return captured.ToString();
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }

    private static int CountOccurrences(string text, string value)
    {
        int count = 0;
        int index = 0;
        while ((index = text.IndexOf(value, index, StringComparison.Ordinal)) >= 0)
        {
            count++;
            index += value.Length;
        }
        return count;
    }

    internal static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
