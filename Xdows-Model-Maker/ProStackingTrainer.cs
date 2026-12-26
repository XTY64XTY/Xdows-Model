using Microsoft.ML;
using Microsoft.ML.Data;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Xdows_Model_Config;

namespace Xdows_Model_Maker;

internal sealed record ProStackingSample(float[] Features, bool Label)
{
    /// <summary>可选的时间排序键（如 PE 时间戳），供 <see cref="ProDatasetSplitMode.TimeOrdered"/> 使用。</summary>
    public long? TimeKey { get; init; }

    /// <summary>文件内容的 SHA-256 摘要，用于剔除完全重复的样本；缺失时该样本不参与去重。</summary>
    public string? ContentHash { get; init; }
}

internal sealed record ProBranchModel(ProBranch Branch, int FeatureCount, ITransformer Model, IDataView TrainingData);

internal sealed class ProStackingTrainingResult
{
    public required ITransformer FusionModel { get; init; }
    public required IDataView FusionTrainingData { get; init; }
    public required IReadOnlyList<ProBranchModel> BranchModels { get; init; }
    public required ProTrainingEvaluation Evaluation { get; init; }
    public required IReadOnlyList<ProFusionTrainingData> OofRows { get; init; }
    public required IReadOnlyList<ProFusionTrainingData> TestRows { get; init; }
    public required IReadOnlyList<string?> OofHashes { get; init; }
    public required IReadOnlyList<string?> TestHashes { get; init; }
    public required ProBranchHealthReport Health { get; init; }

    /// <summary>
    /// 把 OOF 矩阵（训练样本 × 5 分支分数）、测试集分支分数、样本内容哈希与分支健康报告
    /// 落到模型同目录的 <c>pro-oof\</c> 子目录。子目录不在产物复制清单内，不会污染 Models 目录。
    /// </summary>
    public string SaveOofArtifacts(string modelPath)
    {
        string directory = Path.Combine(Path.GetDirectoryName(modelPath) ?? string.Empty, ProOofArtifact.DirectoryName);
        Directory.CreateDirectory(directory);
        string oofPath = Path.Combine(directory, ProOofArtifact.OofMatrixFileName);
        string testPath = Path.Combine(directory, ProOofArtifact.TestScoresFileName);
        string hashPath = Path.Combine(directory, ProOofArtifact.SampleHashesFileName);
        string healthPath = Path.Combine(directory, ProOofArtifact.BranchHealthFileName);

        ProOofArtifact.WriteMatrix(oofPath, OofRows);
        ProOofArtifact.WriteMatrix(testPath, TestRows);
        ProOofArtifact.WriteSampleHashes(hashPath, OofHashes, OofRows, TestHashes, TestRows);
        File.WriteAllText(
            healthPath,
            JsonSerializer.Serialize(Health, new JsonSerializerOptions { WriteIndented = true }),
            new UTF8Encoding(false));
        Console.WriteLine(
            $"  Pro OOF 产物已保存至: {directory}（OOF {OofRows.Count} 行，测试 {TestRows.Count} 行）");
        return directory;
    }

    public void SaveArtifacts(MLContext mlContext, string modelPath, string? onnxPath, double fixedThreshold)
    {
        mlContext.Model.Save(FusionModel, FusionTrainingData.Schema, modelPath);
        foreach (var branch in BranchModels)
            mlContext.Model.Save(branch.Model, branch.TrainingData.Schema, ProBranches.PathFor(branch.Branch, modelPath));

        if (string.IsNullOrWhiteSpace(onnxPath))
            return;

        ExportToOnnx(mlContext, FusionModel, FusionTrainingData, onnxPath);
        foreach (var branch in BranchModels)
            ExportToOnnx(mlContext, branch.Model, branch.TrainingData, ProBranches.PathFor(branch.Branch, onnxPath));

        var manifest = BuildManifest(onnxPath, fixedThreshold);
        manifest.Save(onnxPath);
        Console.WriteLine($"  Pro 模型清单已保存至: {ProModelManifest.ResolvePath(onnxPath)}");
    }

    private ProModelManifest BuildManifest(string fusionOnnxPath, double fixedThreshold)
    {
        return new ProModelManifest
        {
            SchemaVersion = ProModelManifest.CurrentSchemaVersion,
            ModelVersion = typeof(ProStackingTrainingResult).Assembly.GetName().Version?.ToString() ?? "unknown",
            FeatureSchemaVersion = FeatureSchema.Version,
            FeatureCount = FeatureSchema.ProHybridFeatureCount,
            FeatureHash = ProBranches.ComputeFeatureLayoutHash(),
            FusionModelFileName = Path.GetFileName(fusionOnnxPath),
            FusionInputCount = BranchModels.Count,
            Branches = [.. BranchModels
                .OrderBy(branch => (int)branch.Branch)
                .Select(branch => new ProBranchManifestEntry
                {
                    Name = branch.Branch.ToString(),
                    FileName = ProBranches.FileNameFor(branch.Branch, fusionOnnxPath),
                    InputDimension = branch.FeatureCount,
                    FeatureOffset = ProBranches.Offset(branch.Branch),
                    FeatureCount = branch.FeatureCount
                })],
            HashAlgorithm = ImportHashConfig.Algorithm,
            HashSeed = ImportHashConfig.Seed,
            DllHashDimensions = ImportHashConfig.DllHashDimensions,
            ApiHashDimensions = ImportHashConfig.ApiHashDimensions,
            Threshold = fixedThreshold,
            RecommendedThreshold = Evaluation.OperatingThreshold,
            GeneratedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss")
        };
    }

    private static void ExportToOnnx(MLContext mlContext, ITransformer model, IDataView data, string path)
    {
        using var stream = File.Create(path);
        mlContext.Model.ConvertToOnnx(model, data, stream);
    }
}

internal sealed class ProStackingTrainer(MLContext mlContext, TrainingConfig config, ProGbdtLearner branchLearner)
{
    private static readonly ProBranch[] Branches = [.. ProBranches.All];
    private static readonly object TimingLogLock = new();

    /// <summary>
    /// 校验钩子：融合 LR 拟合前回调当前 MLContext，供验证脚本快照随机源状态以核对 OOF 矩阵可重拟合；
    /// 生产流程保持 null，不影响训练结果。
    /// </summary>
    internal static Action<MLContext>? BeforeFusionFit;

    /// <summary>
    /// 分支拟合队列顺序：按单次拟合的期望耗时从高到低排列（ImportBehavior、Standard、RawStat、
    /// Structural、Flash），让最重的分支先占满并行槽位，避免重分支落在队尾拖长整轮。
    /// 只改变调度顺序，不改变各分支的独立模型结果。
    /// </summary>
    internal static readonly ProBranch[] OrderedBranchesByExpectedCost =
    [
        ProBranch.ImportBehavior,
        ProBranch.Standard,
        ProBranch.RawStat,
        ProBranch.Structural,
        ProBranch.Flash
    ];

    private const int RequestedFoldCount = 5;
    private const int MinimumSamplesForParallelBranches = 4_096;
    private readonly MLContext _mlContext = mlContext;
    private readonly TrainingConfig _config = config;
    private readonly ProGbdtLearner _branchLearner = branchLearner;
    private readonly int _maxParallelBranchCount = Math.Clamp(config.ProMaxParallelBranches, 1, Branches.Length);

    public ProStackingTrainingResult Train(IReadOnlyList<ProStackingSample> samples)
    {
        ProDatasetSplitResult split = ProDatasetSplitter.Split(samples, _config);
        IReadOnlyList<ProStackingSample> data = split.Samples;
        IReadOnlyList<int> trainIndices = split.TrainIndices;
        IReadOnlyList<int> testIndices = split.TestIndices;

        int minorityTrainCount = Math.Min(trainIndices.Count(i => data[i].Label), trainIndices.Count(i => !data[i].Label));
        int foldCount = Math.Min(RequestedFoldCount, minorityTrainCount);
        if (foldCount < 2)
            throw new InvalidOperationException("Pro Stacking 至少需要每类 3 个有效样本。");

        Console.WriteLine($"  Pro 架构：{Branches.Length} 路 GBDT + Logistic Regression 融合，OOF={foldCount} 折");
        int parallelBranchCount = data.Count >= MinimumSamplesForParallelBranches
            ? _maxParallelBranchCount
            : 1;
        int trainingThreadCount = TrainingHardware.ResolveTrainingThreadCount(_config.TrainingThreadCount);
        parallelBranchCount = Math.Min(parallelBranchCount, Math.Max(1, trainingThreadCount / 2));
        int threadsPerBranch = Math.Max(1, trainingThreadCount / parallelBranchCount);
        Console.WriteLine($"  Pro 并行度：{parallelBranchCount} 个分支，LightGBM 每分支线程：{threadsPerBranch}");
        var folds = CreateStratifiedFolds(data, trainIndices, foldCount, (_config.RandomSeed ?? 43846) + 1);
        ProDatasetReporter.Print(split, foldCount);
        var oofRows = new List<ProFusionTrainingData>(trainIndices.Count);
        var oofHashes = new List<string?>(trainIndices.Count);
        Stopwatch oofStopwatch = Stopwatch.StartNew();

        for (int fold = 0; fold < folds.Count; fold++)
        {
            var validationSet = folds[fold].ToHashSet();
            var foldTraining = trainIndices.Where(i => !validationSet.Contains(i)).ToArray();
            var branchModels = TrainBranches(data, foldTraining, parallelBranchCount, threadsPerBranch, $"OOF {fold + 1}/{folds.Count}");
            oofRows.AddRange(ScoreSamples(data, folds[fold], branchModels));
            oofHashes.AddRange(folds[fold].Select(index => data[index].ContentHash));
            Console.WriteLine($"  OOF 进度：{fold + 1}/{folds.Count}，累计 {oofStopwatch.Elapsed.TotalSeconds:F1}s");
        }
        oofStopwatch.Stop();
        Console.WriteLine($"  OOF 阶段耗时：{oofStopwatch.Elapsed.TotalSeconds:F1}s");

        IDataView fusionTrainingData = _mlContext.Data.LoadFromEnumerable(oofRows);
        BeforeFusionFit?.Invoke(_mlContext);
        var fusionPipeline = _mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
            new Microsoft.ML.Trainers.SdcaLogisticRegressionBinaryTrainer.Options
            {
                LabelColumnName = nameof(ProFusionTrainingData.Label),
                FeatureColumnName = nameof(ProFusionTrainingData.Features),
                // 单线程训练也要约束融合层，避免 SDCA 并行更新顺序改变输出。
                NumberOfThreads = _config.TrainingThreadCount is > 0 ? _config.TrainingThreadCount : null
            });
        var fusionModel = fusionPipeline.Fit(fusionTrainingData);

        Stopwatch finalTrainingStopwatch = Stopwatch.StartNew();
        var finalBranches = TrainBranches(data, trainIndices, parallelBranchCount, threadsPerBranch, "最终");
        finalTrainingStopwatch.Stop();
        Console.WriteLine($"  最终分支训练耗时：{finalTrainingStopwatch.Elapsed.TotalSeconds:F1}s");
        List<ProFusionTrainingData> testRows = ScoreSamples(data, testIndices, finalBranches);

        IDataView testData = _mlContext.Data.LoadFromEnumerable(testRows);
        var testPredictions = fusionModel.Transform(testData);
        var testMetrics = _mlContext.BinaryClassification.Evaluate(testPredictions);
        var thresholdRows = _mlContext.Data.CreateEnumerable<ThresholdEvaluationRow>(testPredictions, false).ToList();
        var trainMetrics = _mlContext.BinaryClassification.Evaluate(fusionModel.Transform(fusionTrainingData));
        var thresholdSweep = new ThresholdSweep(thresholdRows);
        CostThresholdSelection costSelection = CostSensitiveThreshold.FindMinimumCostThreshold(
            thresholdSweep,
            _config.FalsePositiveCostRatio);
        double operatingThreshold = _config.UseCostSensitiveThreshold
            ? costSelection.Threshold
            : _config.ProThreshold;
        var thresholdMetrics = thresholdSweep.Compute(operatingThreshold);
        var (bestThreshold, bestMetrics) = ModelTrainer.FindBestThreshold(thresholdSweep);
        ThresholdMetrics configuredMetrics = thresholdSweep.Compute(_config.ProThreshold);
        Console.WriteLine(
            $"  代价敏感阈值：{costSelection.Threshold:F2}%（误报代价比 {_config.FalsePositiveCostRatio}，" +
            $"FN {costSelection.Metrics.FalseNegative}，FP {costSelection.Metrics.FalsePositive}，加权代价 {costSelection.Cost:F1}）");
        Console.WriteLine(
            $"  固定阈值 {_config.ProThreshold:F2}% 对照：FN {configuredMetrics.FalseNegative}，FP {configuredMetrics.FalsePositive}，" +
            $"加权代价 {CostSensitiveThreshold.ComputeCost(configuredMetrics, _config.FalsePositiveCostRatio):F1}");
        Console.WriteLine($"  实际采用阈值：{operatingThreshold:F2}%");
        if (_config.UseCostSensitiveThreshold && Math.Abs(operatingThreshold - _config.ProThreshold) > 0.005)
        {
            Console.WriteLine(
                $"  注意：推理端仍使用 TrainingConfig.ProThreshold={_config.ProThreshold:F2}%。" +
                $"若要让线上工作点与本次校准一致，请把 ProThreshold 改为 {operatingThreshold:F2}。");
        }
        int blackSampleCount = 0;
        foreach (var sample in data)
        {
            if (sample.Label)
                blackSampleCount++;
        }
        var testHashes = testIndices.Select(index => data[index].ContentHash).ToList();
        ProBranchHealthReport health = ProBranchHealth.Compute(
            _mlContext,
            _config,
            fusionModel,
            oofRows,
            testRows,
            testMetrics.AreaUnderRocCurve);

        return new ProStackingTrainingResult
        {
            FusionModel = fusionModel,
            FusionTrainingData = fusionTrainingData,
            BranchModels = finalBranches,
            OofRows = oofRows,
            TestRows = testRows,
            OofHashes = oofHashes,
            TestHashes = testHashes,
            Health = health,
            Evaluation = new ProTrainingEvaluation(
                testMetrics.AreaUnderRocCurve,
                testMetrics.AreaUnderPrecisionRecallCurve,
                trainMetrics.AreaUnderRocCurve,
                trainMetrics.AreaUnderRocCurve - testMetrics.AreaUnderRocCurve,
                thresholdMetrics,
                bestMetrics,
                bestThreshold,
                data.Count,
                blackSampleCount,
                data.Count - blackSampleCount,
                FeatureSchema.ProFusionFeatureCount,
                operatingThreshold,
                costSelection,
                configuredMetrics)
        };
    }

    internal List<ProFusionTrainingData> ScoreSamples(
        IReadOnlyList<ProStackingSample> samples,
        IReadOnlyList<int> indices,
        IReadOnlyList<ProBranchModel> branchModels,
        int? maxWorkerCount = null)
    {
        var rows = new ProFusionTrainingData[indices.Count];
        if (rows.Length == 0)
            return [];

        int workerCount = Math.Clamp(maxWorkerCount ?? Environment.ProcessorCount, 1, rows.Length);
        var workers = new BranchPredictionEngines[workerCount];
        try
        {
            for (int worker = 0; worker < workerCount; worker++)
                workers[worker] = new BranchPredictionEngines(_mlContext, branchModels);

            int chunkSize = (rows.Length + workerCount - 1) / workerCount;
            Parallel.For(0, workerCount, worker =>
            {
                BranchPredictionEngines engines = workers[worker];
                int start = worker * chunkSize;
                int end = Math.Min(rows.Length, start + chunkSize);
                for (int position = start; position < end; position++)
                {
                    ProStackingSample sample = samples[indices[position]];
                    rows[position] = new ProFusionTrainingData
                    {
                        Features = engines.Predict(sample.Features),
                        Label = sample.Label
                    };
                }
            });
        }
        finally
        {
            foreach (BranchPredictionEngines engines in workers)
                engines?.Dispose();
        }

        return [.. rows];
    }

    internal IReadOnlyList<ProBranchModel> TrainBranches(
        IReadOnlyList<ProStackingSample> samples,
        IReadOnlyList<int> indices,
        int parallelBranchCount,
        int threadsPerBranch)
    {
        return TrainBranches(samples, indices, parallelBranchCount, threadsPerBranch, "分支");
    }

    /// <summary>
    /// 同一批样本的一组分支拟合：用固定并发度的有序队列按期望耗时从高到低取任务，
    /// OOF 各折与最终分支共用这套调度（每批等待全部完成后才进入打分/融合阶段，
    /// 不改变旧流程的阶段边界与模型结果）。
    /// </summary>
    private IReadOnlyList<ProBranchModel> TrainBranches(
        IReadOnlyList<ProStackingSample> samples,
        IReadOnlyList<int> indices,
        int parallelBranchCount,
        int threadsPerBranch,
        string phase)
    {
        var models = new ProBranchModel[Branches.Length];
        using var queue = new BlockingCollection<ProBranch>(OrderedBranchesByExpectedCost.Length);
        foreach (ProBranch branch in OrderedBranchesByExpectedCost)
            queue.Add(branch);
        queue.CompleteAdding();

        var exceptions = new ConcurrentQueue<Exception>();
        int workerCount = Math.Clamp(parallelBranchCount, 1, OrderedBranchesByExpectedCost.Length);
        var workers = new Task[workerCount];
        for (int worker = 0; worker < workerCount; worker++)
        {
            workers[worker] = Task.Run(() =>
            {
                try
                {
                    foreach (ProBranch branch in queue.GetConsumingEnumerable())
                        models[(int)branch] = TrainBranch(branch, samples, indices, threadsPerBranch, phase);
                }
                catch (Exception ex)
                {
                    exceptions.Enqueue(ex);
                }
            });
        }
        Task.WaitAll(workers);
        if (!exceptions.IsEmpty)
            throw new AggregateException(exceptions);
        return models;
    }

    private ProBranchModel TrainBranch(
        ProBranch branch,
        IReadOnlyList<ProStackingSample> samples,
        IReadOnlyList<int> indices,
        int threadsPerBranch,
        string phase)
    {
        Stopwatch branchStopwatch = Stopwatch.StartNew();
        int featureCount = BranchFeatureCount(branch);
        var rows = new ProBinaryTrainingData[indices.Count];
        for (int position = 0; position < indices.Count; position++)
        {
            ProStackingSample sample = samples[indices[position]];
            rows[position] = new ProBinaryTrainingData
            {
                Features = ExtractBranch(sample.Features, branch),
                Label = sample.Label
            };
        }
        double copySeconds = branchStopwatch.Elapsed.TotalSeconds;
        branchStopwatch.Restart();
        IDataView data = CreateDataView(_mlContext, rows, featureCount);
        double dataViewSeconds = branchStopwatch.Elapsed.TotalSeconds;
        branchStopwatch.Restart();
        ITransformer model = _branchLearner.BuildPipeline(_mlContext, _config, threadsPerBranch).Fit(data);
        double fitSeconds = branchStopwatch.Elapsed.TotalSeconds;
        lock (TimingLogLock)
        {
            Console.WriteLine(
                $"  分支拟合 [{phase}] {branch}：样本 {indices.Count}，复制 {copySeconds:F2}s，" +
                $"DataView {dataViewSeconds:F2}s，Fit {fitSeconds:F2}s");
        }
        return new ProBranchModel(branch, featureCount, model, data);
    }

    internal static IDataView CreateDataView(MLContext mlContext, IEnumerable<ProBinaryTrainingData> rows, int featureCount)
    {
        return mlContext.Data.LoadFromEnumerable(rows, CreateSchema(featureCount));
    }

    internal static SchemaDefinition CreateSchema(int featureCount)
    {
        var schema = SchemaDefinition.Create(typeof(ProBinaryTrainingData));
        schema[nameof(ProBinaryTrainingData.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, featureCount);
        return schema;
    }

    internal static float[] ExtractBranch(float[] features, ProBranch branch)
    {
        return ProBranches.Extract(features, branch);
    }

    internal static void CopyBranch(float[] features, ProBranch branch, Span<float> destination)
    {
        ProBranches.Copy(features, branch, destination);
    }

    internal static int BranchFeatureCount(ProBranch branch)
    {
        return ProBranches.FeatureCount(branch);
    }

    private static List<int[]> CreateStratifiedFolds(IReadOnlyList<ProStackingSample> samples, IReadOnlyList<int> indices, int foldCount, int seed)
    {
        var random = new Random(seed);
        var folds = Enumerable.Range(0, foldCount).Select(_ => new List<int>()).ToArray();
        foreach (bool label in new[] { false, true })
        {
            var labelIndices = indices.Where(i => samples[i].Label == label).OrderBy(_ => random.Next()).ToArray();
            for (int i = 0; i < labelIndices.Length; i++)
                folds[i % foldCount].Add(labelIndices[i]);
        }
        return [.. folds.Select(fold => fold.OrderBy(_ => random.Next()).ToArray())];
    }

    private sealed class BranchPredictionEngines : IDisposable
    {
        private readonly BranchPredictionState?[] _states = new BranchPredictionState?[Branches.Length];

        public BranchPredictionEngines(MLContext mlContext, IReadOnlyList<ProBranchModel> models)
        {
            foreach (var branch in models)
            {
                var engine = mlContext.Model.CreatePredictionEngine<ProBinaryTrainingData, BinaryModelPrediction>(
                    branch.Model,
                    inputSchemaDefinition: CreateSchema(branch.FeatureCount));
                _states[(int)branch.Branch] = new BranchPredictionState(
                    engine,
                    new ProBinaryTrainingData { Features = new float[branch.FeatureCount] });
            }
        }

        public float[] Predict(float[] features)
        {
            var scores = new float[FeatureSchema.ProFusionFeatureCount];
            for (int branchIndex = 0; branchIndex < _states.Length; branchIndex++)
            {
                BranchPredictionState state = _states[branchIndex]
                    ?? throw new InvalidOperationException($"Pro {Branches[branchIndex]} 分支缺少预测引擎。");
                CopyBranch(features, Branches[branchIndex], state.Input.Features);
                scores[branchIndex] = state.Engine.Predict(state.Input).Probability;
            }
            return scores;
        }

        public void Dispose()
        {
            foreach (BranchPredictionState? state in _states)
                state?.Engine.Dispose();
        }

        private sealed record BranchPredictionState(
            PredictionEngine<ProBinaryTrainingData, BinaryModelPrediction> Engine,
            ProBinaryTrainingData Input);
    }
}

public class ProFusionTrainingData
{
    [VectorType(FeatureSchema.ProFusionFeatureCount)]
    public float[] Features { get; set; } = [];
    public bool Label { get; set; }
}

internal sealed class ProFusionLeaveOneOutData
{
    [VectorType(FeatureSchema.ProFusionFeatureCount - 1)]
    public float[] Features { get; set; } = [];
    public bool Label { get; set; }
}

/// <summary>
/// Pro OOF 产物的文件约定与读写格式。二进制矩阵布局：
/// uint32 Magic("XOF1", 0x31464F58)、int32 Version、int32 RowCount、int32 FeatureCount(5)，
/// 随后每行依次为 FeatureCount 个 little-endian float32 与 1 字节标签（0/1）。
/// </summary>
internal static class ProOofArtifact
{
    public const string DirectoryName = "pro-oof";
    public const string OofMatrixFileName = "oof-matrix.bin";
    public const string TestScoresFileName = "test-branch-scores.bin";
    public const string SampleHashesFileName = "sample-hashes.tsv";
    public const string BranchHealthFileName = "branch-health.json";
    public const uint MatrixMagic = 0x31464F58; // "XOF1"
    public const int MatrixVersion = 1;

    public static void WriteMatrix(string path, IReadOnlyList<ProFusionTrainingData> rows)
    {
        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 64 * 1024);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: false);
        writer.Write(MatrixMagic);
        writer.Write(MatrixVersion);
        writer.Write(rows.Count);
        writer.Write(FeatureSchema.ProFusionFeatureCount);
        foreach (ProFusionTrainingData row in rows)
        {
            if (row.Features.Length != FeatureSchema.ProFusionFeatureCount)
                throw new InvalidDataException($"Pro 融合特征维度为 {row.Features.Length}，期望 {FeatureSchema.ProFusionFeatureCount}。");
            foreach (float value in row.Features)
                writer.Write(value);
            writer.Write(row.Label);
        }
    }

    public static List<ProFusionTrainingData> ReadMatrix(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 64 * 1024);
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: false);
        if (reader.ReadUInt32() != MatrixMagic)
            throw new InvalidDataException($"Pro 分数矩阵 {path} 的魔数无效。");
        if (reader.ReadInt32() != MatrixVersion)
            throw new InvalidDataException($"Pro 分数矩阵 {path} 的版本不匹配。");
        int rowCount = reader.ReadInt32();
        int featureCount = reader.ReadInt32();
        if (featureCount != FeatureSchema.ProFusionFeatureCount)
            throw new InvalidDataException($"Pro 分数矩阵 {path} 的特征维度为 {featureCount}，期望 {FeatureSchema.ProFusionFeatureCount}。");
        var rows = new List<ProFusionTrainingData>(rowCount);
        for (int rowIndex = 0; rowIndex < rowCount; rowIndex++)
        {
            var features = new float[featureCount];
            for (int featureIndex = 0; featureIndex < featureCount; featureIndex++)
                features[featureIndex] = reader.ReadSingle();
            bool label = reader.ReadBoolean();
            rows.Add(new ProFusionTrainingData { Features = features, Label = label });
        }
        return rows;
    }

    public static void WriteSampleHashes(
        string path,
        IReadOnlyList<string?> oofHashes,
        IReadOnlyList<ProFusionTrainingData> oofRows,
        IReadOnlyList<string?> testHashes,
        IReadOnlyList<ProFusionTrainingData> testRows)
    {
        if (oofHashes.Count != oofRows.Count)
            throw new InvalidDataException($"OOF 样本哈希数 {oofHashes.Count} 与矩阵行数 {oofRows.Count} 不一致。");
        if (testHashes.Count != testRows.Count)
            throw new InvalidDataException($"测试集样本哈希数 {testHashes.Count} 与矩阵行数 {testRows.Count} 不一致。");

        using var writer = new StreamWriter(path, append: false, new UTF8Encoding(false));
        writer.WriteLine("split\trow\tlabel\tcontent_sha256");
        for (int row = 0; row < oofRows.Count; row++)
        {
            writer.Write("oof\t");
            writer.Write(row.ToString(CultureInfo.InvariantCulture));
            writer.Write('\t');
            writer.Write(oofRows[row].Label ? '1' : '0');
            writer.Write('\t');
            writer.WriteLine(oofHashes[row] ?? string.Empty);
        }
        for (int row = 0; row < testRows.Count; row++)
        {
            writer.Write("test\t");
            writer.Write(row.ToString(CultureInfo.InvariantCulture));
            writer.Write('\t');
            writer.Write(testRows[row].Label ? '1' : '0');
            writer.Write('\t');
            writer.WriteLine(testHashes[row] ?? string.Empty);
        }
    }
}

public sealed class ProBranchMetric
{
    public string Branch { get; set; } = string.Empty;
    public double Auc { get; set; }
    public double TprAtTargetFpr { get; set; }
    public double OofAuc { get; set; }
    public double OofTprAtTargetFpr { get; set; }
}

public sealed class ProLeaveOneOutFusion
{
    public string RemovedBranch { get; set; } = string.Empty;
    public double TestAuc { get; set; }
    public double DeltaVsFusion { get; set; }
}

public sealed class ProBranchHealthReport
{
    public double TargetFalsePositiveRate { get; set; }
    public int OofSamples { get; set; }
    public int TestSamples { get; set; }
    public List<string> BranchOrder { get; set; } = new();
    public List<ProBranchMetric> Branches { get; set; } = new();
    public double?[][] RankCorrelation { get; set; } = Array.Empty<double?[]>();
    public List<ProLeaveOneOutFusion> LeaveOneOutFusion { get; set; } = new();
    public List<float> FusionWeights { get; set; } = new();
    public float FusionBias { get; set; }
}

internal static class ProBranchHealth
{
    public static ProBranchHealthReport Compute(
        MLContext mlContext,
        TrainingConfig config,
        ITransformer fusionModel,
        IReadOnlyList<ProFusionTrainingData> oofRows,
        IReadOnlyList<ProFusionTrainingData> testRows,
        double fusionTestAuc)
    {
        int branchCount = FeatureSchema.ProFusionFeatureCount;
        List<string> branchNames = ProBranches.All.Select(branch => branch.ToString()).ToList();
        double targetFpr = config.ProTargetFalsePositiveRate;
        if (!double.IsFinite(targetFpr) || targetFpr <= 0 || targetFpr >= 1)
            targetFpr = 0.005;

        bool[] oofLabels = oofRows.Select(row => row.Label).ToArray();
        bool[] testLabels = testRows.Select(row => row.Label).ToArray();
        var oofScores = new float[branchCount][];
        var testScores = new float[branchCount][];
        for (int branch = 0; branch < branchCount; branch++)
        {
            oofScores[branch] = new float[oofRows.Count];
            for (int row = 0; row < oofRows.Count; row++)
                oofScores[branch][row] = oofRows[row].Features[branch];
            testScores[branch] = new float[testRows.Count];
            for (int row = 0; row < testRows.Count; row++)
                testScores[branch][row] = testRows[row].Features[branch];
        }

        var branches = new List<ProBranchMetric>(branchCount);
        for (int branch = 0; branch < branchCount; branch++)
        {
            branches.Add(new ProBranchMetric
            {
                Branch = branchNames[branch],
                Auc = FiniteOrZero(ComputeAuc(testScores[branch], testLabels)),
                TprAtTargetFpr = FiniteOrZero(ComputeTprAtFpr(testScores[branch], testLabels, targetFpr)),
                OofAuc = FiniteOrZero(ComputeAuc(oofScores[branch], oofLabels)),
                OofTprAtTargetFpr = FiniteOrZero(ComputeTprAtFpr(oofScores[branch], oofLabels, targetFpr))
            });
        }

        double?[][] rankCorrelation = new double?[branchCount][];
        for (int left = 0; left < branchCount; left++)
        {
            rankCorrelation[left] = new double?[branchCount];
            for (int right = 0; right < branchCount; right++)
            {
                rankCorrelation[left][right] = left == right
                    ? 1.0
                    : ComputeSpearman(testScores[left], testScores[right]);
            }
        }

        var leaveOneOut = new List<ProLeaveOneOutFusion>(branchCount);
        for (int removed = 0; removed < branchCount; removed++)
        {
            var trainRows = new List<ProFusionLeaveOneOutData>(oofRows.Count);
            foreach (ProFusionTrainingData row in oofRows)
            {
                var features = new float[branchCount - 1];
                int target = 0;
                for (int branch = 0; branch < branchCount; branch++)
                {
                    if (branch != removed)
                        features[target++] = row.Features[branch];
                }
                trainRows.Add(new ProFusionLeaveOneOutData { Features = features, Label = row.Label });
            }
            var testLooRows = new List<ProFusionLeaveOneOutData>(testRows.Count);
            foreach (ProFusionTrainingData row in testRows)
            {
                var features = new float[branchCount - 1];
                int target = 0;
                for (int branch = 0; branch < branchCount; branch++)
                {
                    if (branch != removed)
                        features[target++] = row.Features[branch];
                }
                testLooRows.Add(new ProFusionLeaveOneOutData { Features = features, Label = row.Label });
            }

            IDataView trainView = mlContext.Data.LoadFromEnumerable(trainRows);
            IDataView testView = mlContext.Data.LoadFromEnumerable(testLooRows);
            var pipeline = mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(ProFusionLeaveOneOutData.Label),
                featureColumnName: nameof(ProFusionLeaveOneOutData.Features));
            ITransformer model = pipeline.Fit(trainView);
            var metrics = mlContext.BinaryClassification.Evaluate(model.Transform(testView));
            double testAuc = FiniteOrZero(metrics.AreaUnderRocCurve);
            leaveOneOut.Add(new ProLeaveOneOutFusion
            {
                RemovedBranch = branchNames[removed],
                TestAuc = testAuc,
                DeltaVsFusion = testAuc - FiniteOrZero(fusionTestAuc)
            });
        }

        (float[] fusionWeights, float fusionBias) = ExtractFusionParameters(fusionModel);

        return new ProBranchHealthReport
        {
            TargetFalsePositiveRate = targetFpr,
            OofSamples = oofRows.Count,
            TestSamples = testRows.Count,
            BranchOrder = branchNames,
            Branches = branches,
            RankCorrelation = rankCorrelation,
            LeaveOneOutFusion = leaveOneOut,
            FusionWeights = fusionWeights.ToList(),
            FusionBias = fusionBias
        };
    }

    internal static double ComputeAuc(IReadOnlyList<float> scores, IReadOnlyList<bool> labels)
    {
        int count = scores.Count;
        if (count == 0 || labels.Count != count)
            return 0.5;
        long positiveCount = 0;
        for (int index = 0; index < count; index++)
        {
            if (labels[index])
                positiveCount++;
        }
        long negativeCount = count - positiveCount;
        if (positiveCount == 0 || negativeCount == 0)
            return 0.5;

        int[] order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (left, right) =>
        {
            int comparison = scores[left].CompareTo(scores[right]);
            return comparison != 0 ? comparison : left.CompareTo(right);
        });

        double positiveRankSum = 0;
        int position = 0;
        while (position < count)
        {
            int end = position + 1;
            while (end < count && scores[order[end]] == scores[order[position]])
                end++;
            double averageRank = (position + 1 + end) / 2.0;
            for (int k = position; k < end; k++)
            {
                if (labels[order[k]])
                    positiveRankSum += averageRank;
            }
            position = end;
        }

        return (positiveRankSum - positiveCount * (positiveCount + 1) / 2.0)
            / (positiveCount * (double)negativeCount);
    }

    internal static double ComputeTprAtFpr(IReadOnlyList<float> scores, IReadOnlyList<bool> labels, double targetFpr)
    {
        int count = scores.Count;
        if (count == 0 || labels.Count != count)
            return 0;
        int positiveCount = 0;
        int negativeCount = 0;
        for (int index = 0; index < count; index++)
        {
            if (labels[index])
                positiveCount++;
            else
                negativeCount++;
        }
        if (positiveCount == 0 || negativeCount == 0)
            return 0;

        int[] order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (left, right) =>
        {
            int comparison = scores[right].CompareTo(scores[left]);
            return comparison != 0 ? comparison : left.CompareTo(right);
        });

        int truePositives = 0;
        int falsePositives = 0;
        double bestTpr = 0;
        int position = 0;
        while (position < count)
        {
            int end = position + 1;
            while (end < count && scores[order[end]] == scores[order[position]])
                end++;
            for (int k = position; k < end; k++)
            {
                if (labels[order[k]])
                    truePositives++;
                else
                    falsePositives++;
            }
            double falsePositiveRate = falsePositives / (double)negativeCount;
            if (falsePositiveRate <= targetFpr + 1e-12)
                bestTpr = Math.Max(bestTpr, truePositives / (double)positiveCount);
            else
                break;
            position = end;
        }
        return bestTpr;
    }

    internal static double? ComputeSpearman(IReadOnlyList<float> left, IReadOnlyList<float> right)
    {
        if (left.Count != right.Count)
            throw new ArgumentException("秩相关要求两组分数长度一致。");
        int count = left.Count;
        if (count < 2)
            return null;
        double[] leftRanks = ComputeAverageRanks(left);
        double[] rightRanks = ComputeAverageRanks(right);
        double leftMean = leftRanks.Average();
        double rightMean = rightRanks.Average();
        double covariance = 0;
        double leftVariance = 0;
        double rightVariance = 0;
        for (int index = 0; index < count; index++)
        {
            double leftDelta = leftRanks[index] - leftMean;
            double rightDelta = rightRanks[index] - rightMean;
            covariance += leftDelta * rightDelta;
            leftVariance += leftDelta * leftDelta;
            rightVariance += rightDelta * rightDelta;
        }
        if (leftVariance <= 0 || rightVariance <= 0)
            return null;
        return covariance / Math.Sqrt(leftVariance * rightVariance);
    }

    private static double[] ComputeAverageRanks(IReadOnlyList<float> values)
    {
        int count = values.Count;
        int[] order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (left, right) =>
        {
            int comparison = values[left].CompareTo(values[right]);
            return comparison != 0 ? comparison : left.CompareTo(right);
        });
        double[] ranks = new double[count];
        int position = 0;
        while (position < count)
        {
            int end = position + 1;
            while (end < count && values[order[end]] == values[order[position]])
                end++;
            double averageRank = (position + 1 + end) / 2.0;
            for (int k = position; k < end; k++)
                ranks[order[k]] = averageRank;
            position = end;
        }
        return ranks;
    }

    internal static (float[] Weights, float Bias) ExtractFusionParameters(ITransformer fusionModel)
    {
        object? current = fusionModel;
        for (int depth = 0; depth < 8 && current != null; depth++)
        {
            Type type = current.GetType();
            if (type.Name == "LinearBinaryModelParameters")
            {
                PropertyInfo weightsProperty = type.GetProperty("Weights")
                    ?? throw new InvalidOperationException("融合模型缺少 Weights 属性。");
                PropertyInfo biasProperty = type.GetProperty("Bias")
                    ?? throw new InvalidOperationException("融合模型缺少 Bias 属性。");
                object weightsValue = weightsProperty.GetValue(current)
                    ?? throw new InvalidOperationException("融合模型 Weights 为空。");
                float[] weights = weightsValue switch
                {
                    IReadOnlyList<float> list => list.ToArray(),
                    IEnumerable<float> sequence => sequence.ToArray(),
                    _ => throw new InvalidOperationException($"无法读取融合模型权重类型：{weightsValue.GetType().FullName}。")
                };
                object biasValue = biasProperty.GetValue(current)
                    ?? throw new InvalidOperationException("融合模型 Bias 为空。");
                float bias = Convert.ToSingle(biasValue, CultureInfo.InvariantCulture);
                return (weights, bias);
            }

            object? next = null;
            foreach (PropertyInfo property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance))
            {
                if (property.GetIndexParameters().Length != 0)
                    continue;
                if (property.Name is not ("Model" or "SubModel"))
                    continue;
                try
                {
                    next = property.GetValue(current);
                }
                catch
                {
                    next = null;
                }
                if (next != null)
                    break;
            }
            current = next;
        }
        throw new InvalidOperationException("无法从融合模型提取逻辑回归系数。");
    }

    private static double FiniteOrZero(double value) => double.IsFinite(value) ? value : 0.0;
}
