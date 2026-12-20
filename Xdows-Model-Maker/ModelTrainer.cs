using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using Microsoft.ML;
using Microsoft.ML.Data;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Maker;

public class ModelTrainer
{
    private readonly MLContext _mlContext;
    private readonly TrainingConfig _config;
    private readonly ProGbdtLearner _proLearner;
    private ProStackingTrainingResult? _lastProTrainingResult;
    private volatile bool _proTrainingCancelled;
    private Dictionary<string, float[]>? _activeFeatures;
    private bool _sharedProFeaturesEnabled;
    private IReadOnlyList<ProFeatureCacheEntry>? _sharedProEntries;
    private int _sharedProFailedCount;
    private TimeSpan _sharedProElapsed;
    internal TrainingMetrics? LastTrainingMetrics { get; private set; }

    /// <summary>
    /// train-all 单遍特征提取开关：Standard / Flash 与 Pro 在同一会话训练时，只构建一次 Pro 特征缓存，
    /// Standard / Flash 直接从 Pro 混合特征向量中切片（见 <see cref="ProBranches"/> 的偏移定义），
    /// 不再各自整份读取、扫描数据集。单模型训练不启用，保持原有缓存与提取行为。
    /// </summary>
    internal void EnableSharedProFeatureSource()
    {
        _sharedProFeaturesEnabled = true;
    }

    private void EnsureSharedProFeaturesLoaded(IReadOnlyList<FileData> fileData)
    {
        if (_sharedProEntries != null)
            return;

        var proStore = new FeatureCacheStore(_config.FeatureCacheFolder);
        Console.WriteLine($"  Pro 特征缓存：正在读取索引并检查复用项（{fileData.Count} 个文件）...");
        var progressStopwatch = Stopwatch.StartNew();
        long lastReportTick = 0;
        ModelFeatureCacheResult proResult = proStore.LoadOrExtract(
            FeatureCacheModelType.Pro,
            fileData,
            bytes => ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(),
            (done, total) =>
            {
                long now = Stopwatch.GetTimestamp();
                if (done < total && now - Interlocked.Read(ref lastReportTick) < Stopwatch.Frequency / 2)
                    return;
                Interlocked.Exchange(ref lastReportTick, now);
                double rate = done / Math.Max(progressStopwatch.Elapsed.TotalSeconds, 0.001);
                double percent = total > 0 ? done * 100d / total : 100d;
                Console.Write($"\r  Pro 特征缓存：正在提取 {done:N0} / {total:N0}（{percent:F1}%，{rate:N0} 文件/秒）");
            });
        Console.WriteLine();
        _sharedProEntries = proResult.Entries;
        _sharedProFailedCount = fileData.Count - proResult.Entries.Count;
        _sharedProElapsed = proResult.Elapsed;
        Console.WriteLine(
            $"  Pro 特征缓存（单遍提取）：{(proResult.CacheMatched ? "命中" : "未命中")}，复用 {proResult.ReusedCount}，" +
            $"新提取 {proResult.ExtractedCount}，有效 {proResult.Entries.Count}，失败 {_sharedProFailedCount}");
    }

    private Dictionary<string, float[]> LoadSharedBranchFeatures(
        IReadOnlyList<FileData> fileData,
        FeatureCacheModelType modelType)
    {
        EnsureSharedProFeaturesLoaded(fileData);
        ProBranch branch = modelType == FeatureCacheModelType.Flash ? ProBranch.Flash : ProBranch.Standard;
        var map = new Dictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
        foreach (ProFeatureCacheEntry entry in _sharedProEntries!)
            map[entry.FilePath] = ProBranches.Extract(entry.Features, branch);
        Console.WriteLine(
            $"  {modelType} 特征缓存：由 Pro 特征切片派生（{branch}），复用 {map.Count}，失败 {_sharedProFailedCount}");
        return map;
    }

    private bool TryGetCachedFeature(string filePath, out float[] features)
    {
        if (_activeFeatures != null && _activeFeatures.TryGetValue(filePath, out float[]? cached))
        {
            features = cached;
            return true;
        }
        features = Array.Empty<float>();
        return false;
    }

    /// <summary>自动检测模型类型对应的持久化缓存，未命中时提取并写入缓存。</summary>
    private Dictionary<string, float[]> LoadFeaturesWithCache(
        IReadOnlyList<FileData> fileData,
        FeatureCacheModelType modelType,
        Func<byte[], float[]> extractor)
    {
        var store = new FeatureCacheStore(_config.FeatureCacheFolder);
        Console.WriteLine($"  {modelType} 特征缓存：正在读取索引并检查复用项（{fileData.Count} 个文件）...");
        var progressStopwatch = Stopwatch.StartNew();
        long lastReportTick = 0;
        ModelFeatureCacheResult result = store.LoadOrExtract(modelType, fileData, extractor, (done, total) =>
        {
            long now = Stopwatch.GetTimestamp();
            if (done < total && now - Interlocked.Read(ref lastReportTick) < Stopwatch.Frequency / 2)
                return;
            Interlocked.Exchange(ref lastReportTick, now);
            double rate = done / Math.Max(progressStopwatch.Elapsed.TotalSeconds, 0.001);
            double percent = total > 0 ? done * 100d / total : 100d;
            Console.Write($"\r  {modelType} 特征缓存：正在提取 {done:N0} / {total:N0}（{percent:F1}%，{rate:N0} 文件/秒）");
        });
        Console.WriteLine();
        Console.WriteLine(
            $"  {modelType} 特征缓存：{(result.CacheMatched ? "命中" : "未命中")}，复用 {result.ReusedCount}，" +
            $"新提取 {result.ExtractedCount}，失败 {result.FailedCount}，耗时 {result.Elapsed.TotalSeconds:F1}s");
        var map = new Dictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
        foreach (ProFeatureCacheEntry entry in result.Entries)
            map[entry.FilePath] = entry.Features;
        return map;
    }

    public ModelTrainer(TrainingConfig config)
    {
        _config = config;
        _mlContext = new MLContext(seed: config.RandomSeed);
        _proLearner = new ProGbdtLearner();
        _proTrainingCancelled = false;
    }

    public void CancelProTraining()
    {
        _proTrainingCancelled = true;
    }

    public ITransformer TrainModel(List<FileData> fileData, string modelPath, string? onnxPath = null)
    {
        return TrainCore(fileData, modelPath, onnxPath, flash: false);
    }

    public ITransformer TrainFlashModel(List<FileData> fileData, string modelPath, string? onnxPath = null)
    {
        return TrainCore(fileData, modelPath, onnxPath, flash: true);
    }

    public ITransformer TrainModel(List<FileData> fileData)
    {
        return TrainModel(fileData, _config.ModelPath, _config.OnnxPath);
    }

    public ITransformer TrainFlashModel(List<FileData> fileData)
    {
        return TrainFlashModel(fileData, _config.FlashModelPath, _config.FlashOnnxPath);
    }

    public ITransformer? TrainProModel(List<FileData> fileData, string modelPath, string? onnxPath = null)
    {
        return TrainPro(fileData, modelPath, onnxPath);
    }

    public ITransformer? TrainProModel(List<FileData> fileData)
    {
        return TrainProModel(fileData, _config.ProModelPath, _config.ProOnnxPath);
    }

    private ITransformer? TrainPro(List<FileData> fileData, string modelPath, string? onnxPath)
    {
        Console.WriteLine("开始训练 Pro GBDT 混合特征模型...");
        Console.WriteLine($"固定特征组成：Standard {FileFeatures.FeatureCount} 维 + Flash {FlashFileFeatures.FeatureCount} 维 + RawStat {ProRawStatFeatures.TotalCount} 维 + PE结构 {ProHybridFileFeatures.StructuralFeatureCount} 维 + 导入行为 {FeatureSchema.ProImportBehaviorCount} 维");
        Console.WriteLine($"总特征维度：{ProHybridFileFeatures.FeatureCount}");

        if (_proTrainingCancelled)
        {
            Console.WriteLine("Pro 训练已取消。");
            return null;
        }

        Stopwatch cacheStopwatch = Stopwatch.StartNew();
        ProFeatureCache featureCache;
        if (_sharedProFeaturesEnabled)
        {
            // train-all：候选文件的有效性完全由 Pro 特征缓存决定，Standard / Flash 使用其切片时
            // 也只在同一批样本上训练；若之前的阶段已经单遍提取过，这里直接复用。
            EnsureSharedProFeaturesLoaded(fileData);
            _activeFeatures = new Dictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
            foreach (ProFeatureCacheEntry entry in _sharedProEntries!)
                _activeFeatures[entry.FilePath] = entry.Features;
            featureCache = new ProFeatureCache(
                _sharedProEntries!.ToList(),
                fileData.Count - _sharedProEntries.Count,
                _sharedProElapsed);
            cacheStopwatch.Stop();
            Console.WriteLine($"  Pro 特征缓存：复用本次会话单遍提取结果，有效 {_sharedProEntries.Count}，失败 {fileData.Count - _sharedProEntries.Count}");
            Console.WriteLine($"  Pro 特征缓存加载耗时：{cacheStopwatch.Elapsed.TotalSeconds:F1}s");
        }
        else
        {
            var proStore = new FeatureCacheStore(_config.FeatureCacheFolder);
            Console.WriteLine($"  Pro 特征缓存：正在读取索引并检查复用项（{fileData.Count} 个文件）...");
            var progressStopwatch = Stopwatch.StartNew();
            long lastReportTick = 0;
            ModelFeatureCacheResult proResult = proStore.LoadOrExtract(
                FeatureCacheModelType.Pro,
                fileData,
                bytes => ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(),
                (done, total) =>
                {
                    long now = Stopwatch.GetTimestamp();
                    if (done < total && now - Interlocked.Read(ref lastReportTick) < Stopwatch.Frequency / 2)
                        return;
                    Interlocked.Exchange(ref lastReportTick, now);
                    double rate = done / Math.Max(progressStopwatch.Elapsed.TotalSeconds, 0.001);
                    double percent = total > 0 ? done * 100d / total : 100d;
                    Console.Write($"\r  Pro 特征缓存：正在提取 {done:N0} / {total:N0}（{percent:F1}%，{rate:N0} 文件/秒）");
                });
            Console.WriteLine();
            _activeFeatures = new Dictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
            foreach (ProFeatureCacheEntry entry in proResult.Entries)
                _activeFeatures[entry.FilePath] = entry.Features;
            featureCache = new ProFeatureCache(
                proResult.Entries.ToList(),
                fileData.Count - proResult.Entries.Count,
                proResult.Elapsed);
            cacheStopwatch.Stop();
            Console.WriteLine($"  Pro 特征缓存：{(proResult.CacheMatched ? "命中" : "未命中")}，复用 {proResult.ReusedCount}，新提取 {proResult.ExtractedCount}，有效 {proResult.Entries.Count}");
            Console.WriteLine($"  Pro 特征缓存加载耗时：{cacheStopwatch.Elapsed.TotalSeconds:F1}s");
        }
        if (_proTrainingCancelled)
        {
            Console.WriteLine("Pro 训练已取消。");
            return null;
        }

        var result = TrainProStep(featureCache);
        if (result == null)
        {
            Console.WriteLine("警告：Pro 混合特征模型未产生有效模型。");
            return null;
        }

        Console.WriteLine($"正在保存 Pro 模型...");
        try
        {
            Stopwatch exportStopwatch = Stopwatch.StartNew();
            result.SaveArtifacts(_mlContext, modelPath, onnxPath, _config.ProThreshold);
            exportStopwatch.Stop();
            Console.WriteLine($"  Pro 模型保存与导出耗时：{exportStopwatch.Elapsed.TotalSeconds:F1}s");
            Console.WriteLine($"Pro 融合模型和 {ProBranches.All.Count} 个分支模型已保存至: {Path.GetDirectoryName(modelPath)}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Pro 模型导出失败：{ex.Message}");
            return null;
        }

        try
        {
            result.SaveOofArtifacts(modelPath);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"  Pro OOF 产物保存失败：{ex.Message}");
        }

        _lastProTrainingResult = result;
        WriteProEvaluationReport(modelPath, result.Evaluation, result.Health);
        WriteProThresholdManifest(modelPath, onnxPath, result.Evaluation);

        Console.WriteLine($"=== Pro GBDT 混合特征模型训练完成 ===");
        Console.WriteLine($"最终特征维度：{ProHybridFileFeatures.FeatureCount}");
        Console.WriteLine($"测试集 AUC：{result.Evaluation.TestAuc:P4}");
        Console.WriteLine($"训练集 AUC：{result.Evaluation.TrainAuc:P4}");
        Console.WriteLine($"AUC Gap：{result.Evaluation.AucGap:P4}");

        return result.FusionModel;
    }

    private ProStackingTrainingResult? TrainProStep(ProFeatureCache featureCache)
    {
        int featureCount = ProHybridFileFeatures.FeatureCount;

        var samples = new List<ProStackingSample>(featureCache.Entries.Count);
        int emptyFeaturesCount = 0;

        foreach (var entry in featureCache.Entries)
        {
            if (entry.Features.Length != featureCount)
            {
                emptyFeaturesCount++;
            }
            else
            {
                samples.Add(new ProStackingSample(entry.Features, entry.Label)
                {
                    ContentHash = entry.ContentHash
                });
            }
        }

        if (emptyFeaturesCount > 0)
        {
            Console.WriteLine($"  警告：{emptyFeaturesCount} 个缓存样本组装失败");
            Console.WriteLine($"  提示：可使用选项7「清洗非PE文件（含Pro兼容性检查）」功能清理不兼容的文件");
        }

        if (featureCache.FailedCount > 0)
            Console.WriteLine($"  Pro 缓存阶段已跳过 {featureCache.FailedCount} 个不兼容文件");

        if (samples.Count == 0)
        {
            Console.WriteLine("  错误：没有有效的训练数据！");
            return null;
        }

        Console.WriteLine($"  有效训练数据：{samples.Count} 个");

        var blackCount = samples.Count(d => d.Label);
        var whiteCount = samples.Count(d => !d.Label);
        Console.WriteLine($"  黑文件：{blackCount}，白文件：{whiteCount}");

        if (blackCount == 0 || whiteCount == 0)
        {
            Console.WriteLine("  错误：有效数据中只有一类标签，无法训练！");
            return null;
        }

        Console.WriteLine($"  正在训练 Pro {_proLearner.Name} Stacking 模型...");
        var result = new ProStackingTrainer(_mlContext, _config, _proLearner).Train(samples);
        var evaluation = result.Evaluation;
        LastTrainingMetrics = new TrainingMetrics(
            evaluation.TestAuc,
            evaluation.CostThreshold.Metrics.TruePositiveRate,
            evaluation.CostThreshold.Metrics.FalsePositiveRate,
            evaluation.OperatingThreshold,
            evaluation.CostThreshold.Cost);
        Console.WriteLine($"  测试集 AUC: {evaluation.TestAuc:P4}，AUPRC: {evaluation.TestAuprc:P4}");
        Console.WriteLine($"  检出率: {evaluation.TestThresholdMetrics.TruePositiveRate:P4}，误报率: {evaluation.TestThresholdMetrics.FalsePositiveRate:P4}");
        Console.WriteLine($"  OOF 训练 AUC: {evaluation.TrainAuc:P4}，AUC Gap: {evaluation.AucGap:P4}");
        return result;
    }

    private void WriteProEvaluationReport(
        string modelPath,
        ProTrainingEvaluation evaluation,
        ProBranchHealthReport branchHealth)
    {
        try
        {
            string reportPath = Path.ChangeExtension(modelPath, ".evaluation.json");
            var report = new
            {
                GeneratedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"),
                ModelType = "Pro",
                HybridFeatureCount = FeatureSchema.ProHybridFeatureCount,
                FusionFeatureCount = evaluation.FeatureCount,
                Architecture = "5x GBDT branches (Standard/Flash/RawStat/Structural/ImportBehavior) + OOF logistic regression fusion",
                Samples = new
                {
                    Total = evaluation.TotalSamples,
                    Black = evaluation.BlackSamples,
                    White = evaluation.WhiteSamples
                },
                TestMetrics = new
                {
                    Auc = evaluation.TestAuc,
                    Auprc = evaluation.TestAuprc,
                    Accuracy = evaluation.TestThresholdMetrics.Accuracy,
                    TruePositiveRate = evaluation.TestThresholdMetrics.TruePositiveRate,
                    FalsePositiveRate = evaluation.TestThresholdMetrics.FalsePositiveRate,
                    F1Score = evaluation.TestThresholdMetrics.F1Score,
                    ConfusionMatrix = new
                    {
                        TP = evaluation.TestThresholdMetrics.TruePositive,
                        FN = evaluation.TestThresholdMetrics.FalseNegative,
                        FP = evaluation.TestThresholdMetrics.FalsePositive,
                        TN = evaluation.TestThresholdMetrics.TrueNegative
                    }
                },
                TrainMetrics = new { Auc = evaluation.TrainAuc },
                TrainTestGap = new
                {
                    AucGap = evaluation.AucGap,
                    Warning = double.IsNaN(evaluation.AucGap) ? "Evaluation failed" : evaluation.AucGap > 0.05 ? "Possible overfitting" : evaluation.AucGap < -0.02 ? "Anomalous" : null
                },
                BranchHealth = branchHealth,
                BestF1Threshold = new
                {
                    Threshold = evaluation.BestThreshold,
                    F1Score = evaluation.TestBestThresholdMetrics.F1Score,
                    TruePositiveRate = evaluation.TestBestThresholdMetrics.TruePositiveRate,
                    FalsePositiveRate = evaluation.TestBestThresholdMetrics.FalsePositiveRate
                },
                CostSensitiveThreshold = new
                {
                    FalsePositiveCostRatio = _config.FalsePositiveCostRatio,
                    Applied = _config.UseCostSensitiveThreshold,
                    OperatingThreshold = evaluation.OperatingThreshold,
                    Threshold = evaluation.CostThreshold.Threshold,
                    WeightedCost = evaluation.CostThreshold.Cost,
                    TruePositiveRate = evaluation.CostThreshold.Metrics.TruePositiveRate,
                    FalsePositiveRate = evaluation.CostThreshold.Metrics.FalsePositiveRate,
                    ConfusionMatrix = new
                    {
                        TP = evaluation.CostThreshold.Metrics.TruePositive,
                        FN = evaluation.CostThreshold.Metrics.FalseNegative,
                        FP = evaluation.CostThreshold.Metrics.FalsePositive,
                        TN = evaluation.CostThreshold.Metrics.TrueNegative
                    }
                },
                ConfiguredThreshold = new
                {
                    Threshold = _config.ProThreshold,
                    WeightedCost = CostSensitiveThreshold.ComputeCost(evaluation.ConfiguredThresholdMetrics, _config.FalsePositiveCostRatio),
                    TruePositiveRate = evaluation.ConfiguredThresholdMetrics.TruePositiveRate,
                    FalsePositiveRate = evaluation.ConfiguredThresholdMetrics.FalsePositiveRate,
                    ConfusionMatrix = new
                    {
                        TP = evaluation.ConfiguredThresholdMetrics.TruePositive,
                        FN = evaluation.ConfiguredThresholdMetrics.FalseNegative,
                        FP = evaluation.ConfiguredThresholdMetrics.FalsePositive,
                        TN = evaluation.ConfiguredThresholdMetrics.TrueNegative
                    }
                },
                Config = new
                {
                    ProThreshold = _config.ProThreshold,
                    FalsePositiveCostRatio = _config.FalsePositiveCostRatio,
                    WeightOfPositiveExamples = _config.ResolveWeightOfPositiveExamples(),
                    ProLearningRate = _config.ProLearningRate,
                    ProNumberOfLeaves = _config.ProNumberOfLeaves,
                    ProMinimumExampleCountPerLeaf = _config.ProMinimumExampleCountPerLeaf,
                    ProNumberOfIterations = _config.ProNumberOfIterations,
                    ProL1Regularization = _config.ProL1Regularization,
                    ProL2Regularization = _config.ProL2Regularization,
                    Algorithm = _proLearner.Name
                }
            };

            var options = new System.Text.Json.JsonSerializerOptions { WriteIndented = true };
            string json = System.Text.Json.JsonSerializer.Serialize(report, options);
            File.WriteAllText(reportPath, json);
            Console.WriteLine($"  评估报告已保存至: {reportPath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"  评估报告保存失败：{ex.Message}");
        }
    }

    /// <summary>
    /// 把校准出的工作点写成模型旁的阈值清单，让调用端无需手改配置即可采用推荐阈值。
    /// ML.NET 与 ONNX 两个产物各写一份，因为调用端加载的是 ONNX。
    /// </summary>
    private void WriteProThresholdManifest(string modelPath, string? onnxPath, ProTrainingEvaluation evaluation)
    {
        if (!_config.UseCostSensitiveThreshold)
            return;

        var manifest = new ModelThresholdManifest
        {
            ModelMode = nameof(ModelMode.Pro),
            RecommendedThreshold = evaluation.OperatingThreshold,
            SelectionMethod = $"代价敏感（1 误报 = {_config.FalsePositiveCostRatio} 漏报）",
            FalsePositiveCostRatio = _config.FalsePositiveCostRatio,
            FalseNegative = evaluation.TestThresholdMetrics.FalseNegative,
            FalsePositive = evaluation.TestThresholdMetrics.FalsePositive,
            TruePositiveRate = evaluation.TestThresholdMetrics.TruePositiveRate,
            FalsePositiveRate = evaluation.TestThresholdMetrics.FalsePositiveRate,
            EvaluatedSamples = evaluation.TestThresholdMetrics.TruePositive
                + evaluation.TestThresholdMetrics.FalseNegative
                + evaluation.TestThresholdMetrics.FalsePositive
                + evaluation.TestThresholdMetrics.TrueNegative,
            GeneratedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss")
        };

        SaveThresholdManifest(manifest, modelPath, onnxPath);
    }

    /// <summary>
    /// Standard / Flash 的阈值清单。与 Pro 使用同一套代价目标，保证三种模式的工作点口径一致。
    /// </summary>
    private void WriteThresholdManifest(
        string modelPath,
        string? onnxPath,
        ModelMode mode,
        CostThresholdSelection costSelection)
    {
        if (!_config.UseCostSensitiveThreshold)
            return;

        var manifest = new ModelThresholdManifest
        {
            ModelMode = mode.ToString(),
            RecommendedThreshold = costSelection.Threshold,
            SelectionMethod = $"代价敏感（1 误报 = {_config.FalsePositiveCostRatio} 漏报）",
            FalsePositiveCostRatio = _config.FalsePositiveCostRatio,
            FalseNegative = costSelection.Metrics.FalseNegative,
            FalsePositive = costSelection.Metrics.FalsePositive,
            TruePositiveRate = costSelection.Metrics.TruePositiveRate,
            FalsePositiveRate = costSelection.Metrics.FalsePositiveRate,
            EvaluatedSamples = costSelection.Metrics.TruePositive
                + costSelection.Metrics.FalseNegative
                + costSelection.Metrics.FalsePositive
                + costSelection.Metrics.TrueNegative,
            GeneratedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss")
        };

        SaveThresholdManifest(manifest, modelPath, onnxPath);
    }

    private static void SaveThresholdManifest(ModelThresholdManifest manifest, string modelPath, string? onnxPath)
    {
        foreach (string? path in new[] { modelPath, onnxPath })
        {
            if (string.IsNullOrWhiteSpace(path))
                continue;

            try
            {
                manifest.Save(path);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"  阈值清单保存失败（{path}）：{ex.Message}");
            }
        }
    }

    public string PredictPro(ITransformer model, FileData fileData)
    {
        if (_lastProTrainingResult == null)
            throw new InvalidOperationException("当前训练器中没有可用的 Pro Stacking 分支模型。");

        float[] proFeatures = TryGetCachedFeature(fileData.FilePath, out float[] prepared)
            ? prepared
            : ProHybridFeatureExtractor.ExtractFeatures(fileData.FilePath).ToFloatArray();
        var branchScores = new float[FeatureSchema.ProFusionFeatureCount];
        foreach (var branch in _lastProTrainingResult.BranchModels)
        {
            using var engine = _mlContext.Model.CreatePredictionEngine<ProBinaryTrainingData, BinaryModelPrediction>(
                branch.Model,
                inputSchemaDefinition: ProStackingTrainer.CreateSchema(branch.FeatureCount));
            float[] branchFeatures = ProStackingTrainer.ExtractBranch(proFeatures, branch.Branch);
            branchScores[(int)branch.Branch] = engine.Predict(new ProBinaryTrainingData
            {
                Features = branchFeatures
            }).Probability;
        }

        using var fusionEngine = _mlContext.Model.CreatePredictionEngine<ProFusionTrainingData, BinaryModelPrediction>(model);
        var prediction = fusionEngine.Predict(new ProFusionTrainingData
        {
            Features = branchScores,
            Label = fileData.Label
        });
        return FormatPrediction(fileData, prediction, _config.ProThreshold);
    }

    internal ITransformer TrainCore(List<FileData> fileData, string modelPath, string? onnxPath, bool flash)
    {
        LastTrainingMetrics = null;
        int expectedFeatureCount = flash ? FlashFileFeatures.FeatureCount : FileFeatures.FeatureCount;
        string modeLabel = flash ? "Flash " : "";

        Console.WriteLine($"开始训练{modeLabel}模型...");

        FeatureCacheModelType cacheModelType = flash ? FeatureCacheModelType.Flash : FeatureCacheModelType.Standard;
        _activeFeatures = _sharedProFeaturesEnabled
            ? LoadSharedBranchFeatures(fileData, cacheModelType)
            : LoadFeaturesWithCache(
                fileData,
                cacheModelType,
                bytes => flash
                    ? FlashFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray()
                    : FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray());

        var validData = new List<FileData>(fileData.Count);
        var validFeatures = new List<float[]>(fileData.Count);
        int emptyFeaturesCount = 0;
        int emptyBlackCount = 0;
        int emptyWhiteCount = 0;
        int wrongSizeCount = 0;

        foreach (var fd in fileData)
        {
            // Flash 走持久化缓存：缓存里没有即提取失败。此时 fd.FlashFeatures 是未填充的默认值（66 个 0），
            // 不能当作有效样本，否则提取失败的文件会变成看似合法的全零行。
            float[]? features = TryGetCachedFeature(fd.FilePath, out float[] cachedFeatures)
                ? cachedFeatures
                : null;

            if (features == null || features.Length == 0)
            {
                emptyFeaturesCount++;
                if (fd.Label)
                    emptyBlackCount++;
                else
                    emptyWhiteCount++;
            }
            else if (features.Length != expectedFeatureCount)
            {
                wrongSizeCount++;
                if (wrongSizeCount <= 3)
                {
                    Console.WriteLine($"警告：文件 {fd.FilePath} 特征数量为 {features.Length}，期望 {expectedFeatureCount}");
                }
            }
            else
            {
                validData.Add(fd);
                validFeatures.Add(features);
            }
        }

        if (emptyFeaturesCount > 0)
            Console.WriteLine(
                $"警告：{emptyFeaturesCount} 个文件特征为空（提取失败或缺失），已跳过（黑 {emptyBlackCount}，白 {emptyWhiteCount}）");
        if (wrongSizeCount > 0)
            Console.WriteLine($"警告：{wrongSizeCount} 个文件特征数量不正确");

        if (validData.Count == 0)
        {
            Console.WriteLine("错误：没有有效的训练数据！");
            return null!;
        }

        Console.WriteLine($"有效训练数据：{validData.Count} 个");

        IDataView fullDataView;
        string labelColumnName;
        List<BinaryTrainingData>? standardRows = null;
        List<FlashBinaryTrainingData>? flashRows = null;

        if (flash)
        {
            flashRows = new List<FlashBinaryTrainingData>(validData.Count);
            for (int i = 0; i < validData.Count; i++)
            {
                flashRows.Add(new FlashBinaryTrainingData
                {
                    Features = validFeatures[i],
                    Label = validData[i].Label
                });
            }
            fullDataView = _mlContext.Data.LoadFromEnumerable(flashRows);
            labelColumnName = nameof(FlashBinaryTrainingData.Label);
        }
        else
        {
            standardRows = new List<BinaryTrainingData>(validData.Count);
            for (int i = 0; i < validData.Count; i++)
            {
                standardRows.Add(new BinaryTrainingData
                {
                    Features = validFeatures[i],
                    Label = validData[i].Label
                });
            }
            fullDataView = _mlContext.Data.LoadFromEnumerable(standardRows);
            labelColumnName = nameof(BinaryTrainingData.Label);
        }

        IDataView trainData;
        IDataView testData;
        if (flash)
        {
            // 按文件路径哈希的确定性分层切分（见 FlashHoldoutSplit）：不依赖 MLContext 的随机状态，
            // 数据集增长、行序变化或同一会话先训练了别的模型，都不会改变已有文件的归属。
            FlashHoldoutSplitResult split = FlashHoldoutSplit.Partition(validData, _config.BlackFolder, _config.WhiteFolder);
            trainData = _mlContext.Data.LoadFromEnumerable(split.TrainIndices.Select(index => flashRows![index]).ToList());
            testData = _mlContext.Data.LoadFromEnumerable(split.TestIndices.Select(index => flashRows![index]).ToList());
            Console.WriteLine(
                $"Flash 分层切分：训练 {split.TrainIndices.Count}（黑 {split.TrainBlackCount}，白 {split.TrainWhiteCount}），" +
                $"测试 {split.TestIndices.Count}（黑 {split.TestBlackCount}，白 {split.TestWhiteCount}）");
            // 保留测试集落盘：评估器用 --holdout 读这份清单，对新模型做不掺训练样本的评估。
            string holdoutPath = FlashHoldoutSplit.SaveHoldoutList(
                Path.GetDirectoryName(modelPath) ?? string.Empty,
                Path.GetFileNameWithoutExtension(modelPath),
                split.TestIndices.Select(index => validData[index].FilePath));
            Console.WriteLine($"Flash 保留测试集清单已保存至: {holdoutPath}");
        }
        else
        {
            var split = StandardTrainingPolicy.CreateStratifiedHoldout(
                standardRows!,
                testFraction: 0.2,
                _config.RandomSeed ?? 43846);
            trainData = _mlContext.Data.LoadFromEnumerable(split.Train);
            testData = _mlContext.Data.LoadFromEnumerable(split.Test);
            Console.WriteLine($"Standard 分层切分：训练 {split.Train.Count}，测试 {split.Test.Count}");
        }

        var pipeline = flash ? BuildFlashPipeline(labelColumnName) : BuildPipeline(labelColumnName);

        Console.WriteLine($"正在训练{modeLabel}LightGBM 模型...");
        var fitStopwatch = Stopwatch.StartNew();
        var evaluationModel = pipeline.Fit(trainData);
        fitStopwatch.Stop();
        Console.WriteLine($"{modeLabel}LightGBM 训练完成，耗时 {fitStopwatch.Elapsed.TotalSeconds:F1}s。");

        Console.WriteLine($"正在评估{modeLabel}模型...");
        double threshold = flash ? _config.FlashThreshold : _config.StandardThreshold;
        CostThresholdSelection costSelection = EvaluateModel(
            evaluationModel,
            testData,
            labelColumnName,
            threshold,
            flash ? null : _config.StandardTargetFalsePositiveRate);

        ITransformer model = evaluationModel;
        if (!flash)
        {
            Console.WriteLine("正在使用全部有效样本重训最终 Standard 模型...");
            fitStopwatch.Restart();
            model = pipeline.Fit(fullDataView);
            fitStopwatch.Stop();
            Console.WriteLine($"Standard 全量重训完成，耗时 {fitStopwatch.Elapsed.TotalSeconds:F1}s。");
        }

        Console.WriteLine($"正在保存{modeLabel}ML.NET 模型到：{modelPath}");
        _mlContext.Model.Save(model, fullDataView.Schema, modelPath);
        Console.WriteLine($"{modeLabel}ML.NET 模型保存成功!");

        if (!string.IsNullOrEmpty(onnxPath))
        {
            Console.WriteLine($"正在导出{modeLabel}ONNX 模型到：{onnxPath}");
            try
            {
                ExportToOnnx(model, fullDataView, onnxPath);
                Console.WriteLine($"{modeLabel}ONNX 模型导出成功!");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"{modeLabel}ONNX 导出失败：{ex.Message}");
                Console.WriteLine("注意：并非所有 ML.NET 模型都支持导出为 ONNX 格式。");
            }
        }

        WriteThresholdManifest(
            modelPath,
            onnxPath,
            flash ? ModelMode.Flash : ModelMode.Standard,
            costSelection);

        return model;
    }

    private void ExportToOnnx(ITransformer model, IDataView dataView, string onnxPath)
    {
        using var stream = File.Create(onnxPath);
        _mlContext.Model.ConvertToOnnx(model, dataView, stream);
    }

    private IEstimator<ITransformer> BuildPipeline(string labelColumnName)
    {
        var options = new Microsoft.ML.Trainers.LightGbm.LightGbmBinaryTrainer.Options
        {
            LabelColumnName = labelColumnName,
            FeatureColumnName = "Features",
            LearningRate = _config.LearningRate,
            NumberOfLeaves = _config.NumberOfLeaves,
            MinimumExampleCountPerLeaf = _config.MinimumExampleCountPerLeaf,
            NumberOfIterations = _config.NumberOfIterations,
            NumberOfThreads = TrainingHardware.ResolveTrainingThreadCount(_config.TrainingThreadCount),
            ForceColumnWise = _config.ForceColumnWiseHistogram,
            WeightOfPositiveExamples = _config.ResolveWeightOfPositiveExamples(),
            Deterministic = true,
            Seed = _config.RandomSeed,
            Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
            {
                L1Regularization = _config.StandardL1Regularization,
                L2Regularization = _config.StandardL2Regularization,
                MaximumTreeDepth = _config.StandardMaximumTreeDepth,
                FeatureFraction = _config.StandardFeatureFraction,
                SubsampleFraction = _config.StandardSubsampleFraction,
                SubsampleFrequency = 1
            }
        };

        return _mlContext.BinaryClassification.Trainers.LightGbm(options);
    }

    private IEstimator<ITransformer> BuildFlashPipeline(string labelColumnName)
    {
        var options = new Microsoft.ML.Trainers.LightGbm.LightGbmBinaryTrainer.Options
        {
            LabelColumnName = labelColumnName,
            FeatureColumnName = "Features",
            LearningRate = _config.FlashLearningRate,
            NumberOfLeaves = _config.FlashNumberOfLeaves,
            MinimumExampleCountPerLeaf = _config.FlashMinimumExampleCountPerLeaf,
            NumberOfIterations = _config.FlashNumberOfIterations,
            NumberOfThreads = TrainingHardware.ResolveTrainingThreadCount(_config.TrainingThreadCount),
            ForceColumnWise = _config.ForceColumnWiseHistogram,
            WeightOfPositiveExamples = _config.ResolveWeightOfPositiveExamples(),
            Deterministic = true,
            Seed = _config.RandomSeed,
            Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
            {
                L1Regularization = _config.FlashL1Regularization,
                L2Regularization = _config.FlashL2Regularization,
                MaximumTreeDepth = _config.FlashMaximumTreeDepth
            }
        };

        return _mlContext.BinaryClassification.Trainers.LightGbm(options);
    }

    private CostThresholdSelection EvaluateModel(
        ITransformer model,
        IDataView testData,
        string labelColumnName,
        double threshold,
        double? maximumFalsePositiveRate = null)
    {
        var predictions = model.Transform(testData);

        var metrics = _mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: labelColumnName);
        var rows = _mlContext.Data.CreateEnumerable<ThresholdEvaluationRow>(predictions, reuseRowObject: false).ToList();
        var sweep = new ThresholdSweep(rows);
        var thresholdMetrics = sweep.Compute(threshold);

        Console.WriteLine("=== 模型评估结果 ===");
        Console.WriteLine($"AUC: {metrics.AreaUnderRocCurve:P4}");
        Console.WriteLine($"AUPRC: {metrics.AreaUnderPrecisionRecallCurve:P4}");
        Console.WriteLine($"判毒阈值: {threshold:F2}%");
        Console.WriteLine($"准确率 (Accuracy): {thresholdMetrics.Accuracy:P4}");
        Console.WriteLine($"检出率 (TPR): {thresholdMetrics.TruePositiveRate:P4}");
        Console.WriteLine($"误报率 (FPR): {thresholdMetrics.FalsePositiveRate:P4}");
        Console.WriteLine($"F1 分数: {thresholdMetrics.F1Score:P4}");

        Console.WriteLine("混淆矩阵:");
        Console.WriteLine($"TP: {thresholdMetrics.TruePositive}, FN: {thresholdMetrics.FalseNegative}");
        Console.WriteLine($"FP: {thresholdMetrics.FalsePositive}, TN: {thresholdMetrics.TrueNegative}");

        if (maximumFalsePositiveRate.HasValue)
        {
            var constrained = StandardTrainingPolicy.FindThresholdAtMaximumFalsePositiveRate(
                sweep,
                maximumFalsePositiveRate.Value);
            Console.WriteLine($"低误报校准（FPR <= {maximumFalsePositiveRate.Value:P2}）:");
            Console.WriteLine($"推荐阈值: {constrained.Threshold:F1}%");
            Console.WriteLine($"检出率 (TPR): {constrained.Metrics.TruePositiveRate:P4}");
            Console.WriteLine($"误报率 (FPR): {constrained.Metrics.FalsePositiveRate:P4}");
        }

        CostThresholdSelection costSelection = CostSensitiveThreshold.FindMinimumCostThreshold(
            sweep,
            _config.FalsePositiveCostRatio);
        LastTrainingMetrics = new TrainingMetrics(
            metrics.AreaUnderRocCurve,
            costSelection.Metrics.TruePositiveRate,
            costSelection.Metrics.FalsePositiveRate,
            costSelection.Threshold,
            costSelection.Cost);
        Console.WriteLine($"代价敏感校准（1 误报 = {_config.FalsePositiveCostRatio} 漏报）:");
        Console.WriteLine($"推荐阈值: {costSelection.Threshold:F2}%");
        Console.WriteLine($"检出率 (TPR): {costSelection.Metrics.TruePositiveRate:P4}");
        Console.WriteLine($"误报率 (FPR): {costSelection.Metrics.FalsePositiveRate:P4}");
        Console.WriteLine($"FN: {costSelection.Metrics.FalseNegative}, FP: {costSelection.Metrics.FalsePositive}");
        Console.WriteLine(
            $"加权代价: {costSelection.Cost:F1}（固定阈值 {threshold:F2}% 为 " +
            $"{CostSensitiveThreshold.ComputeCost(thresholdMetrics, _config.FalsePositiveCostRatio):F1}）");

        return costSelection;
    }

    internal static ThresholdMetrics ComputeThresholdMetrics(List<ThresholdEvaluationRow> rows, double threshold)
    {
        return new ThresholdSweep(rows).Compute(threshold);
    }

    internal static ThresholdMetrics CreateThresholdMetrics(
        long truePositive,
        long falseNegative,
        long falsePositive,
        long trueNegative)
    {
        long total = truePositive + falseNegative + falsePositive + trueNegative;
        double accuracy = total > 0 ? (double)(truePositive + trueNegative) / total : 0;
        double precision = truePositive + falsePositive > 0 ? (double)truePositive / (truePositive + falsePositive) : 0;
        double truePositiveRate = truePositive + falseNegative > 0 ? (double)truePositive / (truePositive + falseNegative) : 0;
        double falsePositiveRate = falsePositive + trueNegative > 0 ? (double)falsePositive / (falsePositive + trueNegative) : 0;
        double f1Score = precision + truePositiveRate > 0 ? 2 * precision * truePositiveRate / (precision + truePositiveRate) : 0;

        return new ThresholdMetrics(
            truePositive,
            falseNegative,
            falsePositive,
            trueNegative,
            accuracy,
            truePositiveRate,
            falsePositiveRate,
            f1Score);
    }

    internal static (double threshold, ThresholdMetrics metrics) FindBestThreshold(List<ThresholdEvaluationRow> rows)
    {
        return FindBestThreshold(new ThresholdSweep(rows));
    }

    internal static (double threshold, ThresholdMetrics metrics) FindBestThreshold(ThresholdSweep sweep)
    {
        double bestThreshold = 50;
        ThresholdMetrics? bestMetrics = null;

        for (double threshold = 50; threshold <= 99.9; threshold += 0.1)
        {
            var metrics = sweep.Compute(threshold);
            if (bestMetrics == null ||
                metrics.F1Score > bestMetrics.F1Score + 0.000001 ||
                (Math.Abs(metrics.F1Score - bestMetrics.F1Score) <= 0.000001 &&
                 metrics.FalsePositiveRate < bestMetrics.FalsePositiveRate) ||
                (Math.Abs(metrics.F1Score - bestMetrics.F1Score) <= 0.000001 &&
                 Math.Abs(metrics.FalsePositiveRate - bestMetrics.FalsePositiveRate) <= 0.000001 &&
                 metrics.TruePositiveRate > bestMetrics.TruePositiveRate))
            {
                bestThreshold = threshold;
                bestMetrics = metrics;
            }
        }

        return (bestThreshold, bestMetrics ?? sweep.Compute(bestThreshold));
    }

    public string Predict(ITransformer model, FileData fileData)
    {
        var predictionEngine = _mlContext.Model.CreatePredictionEngine<BinaryTrainingData, BinaryModelPrediction>(model);
        float[] features = TryGetCachedFeature(fileData.FilePath, out float[] cachedFeatures)
            ? cachedFeatures
            : FeatureExtractor.ExtractFromBytes(File.ReadAllBytes(fileData.FilePath)).ToFloatArray();
        var prediction = predictionEngine.Predict(new BinaryTrainingData
        {
            Features = features,
            Label = fileData.Label
        });
        return FormatPrediction(fileData, prediction, _config.StandardThreshold);
    }

    public string PredictFlash(ITransformer model, FileData fileData)
    {
        var predictionEngine = _mlContext.Model.CreatePredictionEngine<FlashBinaryTrainingData, BinaryModelPrediction>(model);
        float[] flashFeatures = TryGetCachedFeature(fileData.FilePath, out float[] cachedFeatures)
            ? cachedFeatures
            : FlashFeatureExtractor.ExtractFromBytes(File.ReadAllBytes(fileData.FilePath)).ToFloatArray();
        var prediction = predictionEngine.Predict(new FlashBinaryTrainingData
        {
            Features = flashFeatures,
            Label = fileData.Label
        });
        return FormatPrediction(fileData, prediction, _config.FlashThreshold);
    }

    internal static string FormatPredictionForTest(
        string filePath,
        bool isMaliciousSample,
        bool predictedMalicious,
        float probability,
        float score,
        double threshold)
    {
        string fileName = Path.GetFileName(filePath);
        if (fileName.Length == 64 && fileName.All(Uri.IsHexDigit))
            fileName = $"{fileName[..8]}…{fileName[^8..]}";
        else if (fileName.Length > 40)
            fileName = $"{fileName[..18]}…{fileName[^18..]}";
        return $"{(isMaliciousSample ? "黑" : "白")} {fileName}→{(predictedMalicious ? "黑" : "白")} {probability:P2}";
    }

    private static string FormatPrediction(FileData fileData, BinaryModelPrediction prediction, double threshold)
    {
        bool thresholdedLabel = prediction.Probability * 100 >= threshold;
        return FormatPredictionForTest(
            fileData.FilePath, fileData.Label, thresholdedLabel,
            prediction.Probability, prediction.Score, threshold);
    }
}

public class BinaryTrainingData
{
    [VectorType(FileFeatures.FeatureCount)]
    public float[] Features { get; set; } = Array.Empty<float>();

    public bool Label { get; set; }
}

public class ThresholdEvaluationRow
{
    public bool Label { get; set; }
    public float Probability { get; set; }
}

internal sealed record TrainingMetrics(
    double Auc,
    double TruePositiveRate,
    double FalsePositiveRate,
    double Threshold,
    double Cost);

public record ThresholdMetrics(
    long TruePositive,
    long FalseNegative,
    long FalsePositive,
    long TrueNegative,
    double Accuracy,
    double TruePositiveRate,
    double FalsePositiveRate,
    double F1Score);

public record ProTrainingEvaluation(
    double TestAuc,
    double TestAuprc,
    double TrainAuc,
    double AucGap,
    ThresholdMetrics TestThresholdMetrics,
    ThresholdMetrics TestBestThresholdMetrics,
    double BestThreshold,
    int TotalSamples,
    int BlackSamples,
    int WhiteSamples,
    int FeatureCount,
    double OperatingThreshold,
    CostThresholdSelection CostThreshold,
    ThresholdMetrics ConfiguredThresholdMetrics);

public class FlashBinaryTrainingData
{
    [VectorType(FlashFileFeatures.FeatureCount)]
    public float[] Features { get; set; } = Array.Empty<float>();

    public bool Label { get; set; }
}

public class ProBinaryTrainingData
{
    public float[] Features { get; set; } = Array.Empty<float>();

    public bool Label { get; set; }
}

public class BinaryModelPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedLabel { get; set; }

    [ColumnName("Score")]
    public float Score { get; set; }

    [ColumnName("Probability")]
    public float Probability { get; set; }
}

internal sealed record FlashHoldoutSplitResult(
    IReadOnlyList<int> TrainIndices,
    IReadOnlyList<int> TestIndices,
    int TrainBlackCount,
    int TrainWhiteCount,
    int TestBlackCount,
    int TestWhiteCount);

/// <summary>
/// Flash 的保留测试集（holdout）切分：每个文件按「相对类别根目录的路径」的 SHA-256 得到一个只取决于
/// 文件自身的键，键落在前 <see cref="TestFraction"/> 的进测试集，其余进训练集。两个类别用同一条规则，
/// 因此分层比例一致；文件的归属与数据集大小、行序和 MLContext 的随机状态都无关：数据集增长、行序变化、
/// 同一会话里先训练了别的模型，都不会改变已有文件的归属。
/// </summary>
internal static class FlashHoldoutSplit
{
    public const double TestFraction = 0.2;
    public const string HoldoutDirectoryName = "holdout";
    public const string HoldoutFileSuffix = ".holdout.txt";

    public static bool IsHoldout(string classRoot, string filePath)
    {
        ulong key = BinaryPrimitives.ReadUInt64LittleEndian(
            SHA256.HashData(Encoding.UTF8.GetBytes(ResolveRelativePath(classRoot, filePath))));
        // 取高 53 位映射到 [0, 1)：double 能精确表示，键落在比例边界附近时归属也不会受舍入影响。
        return (key >> 11) * (1.0 / (1UL << 53)) < TestFraction;
    }

    public static FlashHoldoutSplitResult Partition(
        IReadOnlyList<FileData> files,
        string blackRoot,
        string whiteRoot)
    {
        var train = new List<int>(files.Count);
        var test = new List<int>(files.Count / 5 + 1);
        int trainBlack = 0;
        int trainWhite = 0;
        int testBlack = 0;
        int testWhite = 0;
        for (int index = 0; index < files.Count; index++)
        {
            FileData file = files[index];
            if (IsHoldout(file.Label ? blackRoot : whiteRoot, file.FilePath))
            {
                test.Add(index);
                if (file.Label) testBlack++;
                else testWhite++;
            }
            else
            {
                train.Add(index);
                if (file.Label) trainBlack++;
                else trainWhite++;
            }
        }

        return new FlashHoldoutSplitResult(train, test, trainBlack, trainWhite, testBlack, testWhite);
    }

    /// <summary>把保留测试集写成按路径排序的文本清单（每行一个绝对路径），返回清单路径。</summary>
    public static string SaveHoldoutList(
        string outputDirectory,
        string modelFileBaseName,
        IEnumerable<string> holdoutPaths)
    {
        string directory = Path.Combine(outputDirectory, HoldoutDirectoryName);
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, modelFileBaseName + HoldoutFileSuffix);
        File.WriteAllLines(
            path,
            holdoutPaths.Select(Path.GetFullPath).OrderBy(item => item, StringComparer.OrdinalIgnoreCase),
            new UTF8Encoding(false));
        return path;
    }

    private static string ResolveRelativePath(string classRoot, string filePath)
    {
        try
        {
            string fullPath = Path.GetFullPath(filePath);
            string root = Path.GetFullPath(classRoot)
                .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            return fullPath.StartsWith(root, StringComparison.OrdinalIgnoreCase)
                ? fullPath[root.Length..]
                : fullPath;
        }
        catch
        {
            // 路径无法规范化（含非法字符等）时直接用原始路径，切分仍然是确定的。
            return filePath;
        }
    }
}
