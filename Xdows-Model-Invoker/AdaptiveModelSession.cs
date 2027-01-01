using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Xdows_Model_Config;

namespace Xdows_Model_Invoker;

public readonly record struct AdaptiveScanResult(ScanVerdict Verdict, float Probability, ModelMode FinalMode);

/// <summary>
/// Adaptive 级联单次扫描的四阶段耗时（仅在设置 <see cref="AdaptiveModelSession.PhaseObserver"/> 时记录）。
/// FlashStage 包含 Flash 分区读取、特征提取与 Flash 推理；EscalationRead 是升级到 Pro 时续读整文件的额外耗时；
/// ProExtraction 是复核特征提取；OnnxInference 是复核推理。使用分区复核模型时无需续读。
/// </summary>
public readonly record struct AdaptiveScanPhases(
    TimeSpan FlashStage,
    TimeSpan EscalationRead,
    TimeSpan ProExtraction,
    TimeSpan OnnxInference,
    ModelMode FinalMode);

/// <summary>
/// Adaptive 使用的 Flash 与 Pro 推荐阈值（Suspicious 区间下限），来自各自的 *.threshold.json 清单。
/// 固定阈值仍由 <see cref="TrainingConfig"/> 承载，二者分开。
/// </summary>
internal readonly record struct AdaptiveRecommendedThresholds(float Flash, float Pro);

public sealed class AdaptiveModelSession : IDisposable
{
    private readonly InferenceSession _flashSession;
    private readonly InferenceSession _reviewSession;
    private readonly bool _boundedReview;
    private readonly ProEnsembleSession? _proEnsemble;
    private readonly int _proSingleModelDimension;
    private readonly TrainingConfig _config;
    private readonly AdaptiveRecommendedThresholds _recommended;

    /// <summary>
    /// 可选的扫描阶段耗时观察者：<see cref="ScanFile(string)"/> 每完成一次扫描就回调一次。
    /// 只有基准工具会设置它；为 null 时扫描路径不做任何计时，也不产生额外分配。非线程安全，仅供串行基准使用。
    /// </summary>
    public Action<AdaptiveScanPhases>? PhaseObserver { get; set; }

    internal AdaptiveModelSession(string flashPath, string proPath, TrainingConfig config, AdaptiveRecommendedThresholds recommended)
    {
        _config = config;
        _recommended = recommended;
        string reviewPath = Path.Combine(Path.GetDirectoryName(proPath) ?? string.Empty, ModelLayout.AdaptiveReviewFileName);
        _boundedReview = File.Exists(reviewPath);
        using var options = ModelInvoker.CreateSessionOptions();
        options.IntraOpNumThreads = 1;
        _flashSession = new InferenceSession(flashPath, options);
        try
        {
            ValidateDimension(_flashSession, FeatureSchema.FlashFeatureCount, "Flash");
            _reviewSession = new InferenceSession(_boundedReview ? reviewPath : proPath, options);
            int dimension = ProEnsembleSession.ReadFeatureDimension(_reviewSession);
            if (_boundedReview)
            {
                ValidateReview(_reviewSession);
            }
            else if (dimension == FeatureSchema.ProFusionFeatureCount)
                _proEnsemble = new ProEnsembleSession(proPath, dimension);
            else if (dimension == FeatureSchema.ProHybridFeatureCount)
                _proSingleModelDimension = dimension;
            else
                throw new InvalidOperationException($"Pro 模型维度为 {dimension}，期望融合维度 {FeatureSchema.ProFusionFeatureCount} 或混合特征维度 {FeatureSchema.ProHybridFeatureCount}。");
        }
        catch
        {
            _reviewSession?.Dispose();
            _flashSession.Dispose();
            throw;
        }
    }

    public AdaptiveScanResult ScanFile(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException("找不到指定文件", filePath);

        Action<AdaptiveScanPhases>? phaseObserver = PhaseObserver;
        long scanStart = phaseObserver == null ? 0 : Stopwatch.GetTimestamp();
        long flashFinished = 0, readFinished = 0, extracted = 0;

        // 整条级联只用一个句柄：Flash 阶段只读 head/tail 分区（≤512KB+128KB 的 I/O），避免为最终判定 Safe 的文件读全量；
        // 升级到 Pro 时把已读入的 head 直接当作整文件缓冲的前半段，只续读它之后的字节，不再丢弃重读。
        float[] flashFeatures;
        float flashProbability;
        byte[] bytes;
        using (var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.SequentialScan))
        {
            long fileSize = fs.Length;
            if (fileSize == 0)
                throw new NotSupportedException("不支持该文件类型");

            flashFeatures = ReadFlashFeatures(fs, fileSize, out byte[] headBuf).ToFloatArray();
            flashProbability = ModelInvoker.RunProbability(
                _flashSession,
                flashFeatures,
                FeatureSchema.FlashFeatureCount);
            var flashDecision = AdaptiveDecisionPolicy.EvaluateIntermediate(flashProbability, _config.FlashThreshold);
            if (phaseObserver != null)
                flashFinished = Stopwatch.GetTimestamp();
            if (flashDecision != AdaptiveIntermediateDecision.Escalate)
            {
                AdaptiveScanResult safeResult = CreateSafeResult(flashProbability, ModelMode.Flash);
                if (phaseObserver != null)
                    phaseObserver(new AdaptiveScanPhases(
                        Stopwatch.GetElapsedTime(scanStart, flashFinished),
                        TimeSpan.Zero,
                        TimeSpan.Zero,
                        TimeSpan.Zero,
                        ModelMode.Flash));
                return safeResult;
            }

            bytes = _boundedReview ? headBuf : ReadWholeFile(fs, headBuf, fileSize, filePath);
            if (phaseObserver != null)
                readFinished = _boundedReview ? flashFinished : Stopwatch.GetTimestamp();
        }

        if (!FeatureExtractor.IsPeFile(bytes))
            throw new NotSupportedException("不支持该文件类型");

        float[] reviewFeatures;
        if (_boundedReview)
        {
            reviewFeatures = AdaptiveReviewFeatures.Compose(bytes, flashFeatures, flashProbability);
        }
        else
        {
            var standard = FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            reviewFeatures = AdaptiveFeatureComposer.ComposePro(bytes, standard, flashFeatures);
        }
        if (phaseObserver != null)
            extracted = Stopwatch.GetTimestamp();
        float probability = _proEnsemble != null
            ? _proEnsemble.Predict(_reviewSession, reviewFeatures)
            : ModelInvoker.RunProbability(_reviewSession, reviewFeatures, _boundedReview ? reviewFeatures.Length : _proSingleModelDimension);
        if (!float.IsFinite(probability) || probability is < 0 or > 100)
            throw new InvalidDataException("Adaptive 复核模型返回了无效概率。");
        var finalMode = _boundedReview ? ModelMode.Adaptive : ModelMode.Pro;
        AdaptiveScanResult result = CreateResult(probability, _config.ProThreshold, _recommended.Pro, finalMode);
        if (phaseObserver != null)
        {
            long finished = Stopwatch.GetTimestamp();
            phaseObserver(new AdaptiveScanPhases(
                Stopwatch.GetElapsedTime(scanStart, flashFinished),
                Stopwatch.GetElapsedTime(flashFinished, readFinished),
                Stopwatch.GetElapsedTime(readFinished, extracted),
                Stopwatch.GetElapsedTime(extracted, finished),
                finalMode));
        }
        return result;
    }

    /// <summary>
    /// Flash 阶段的分区读取，读法与 <see cref="FlashFeatureExtractor.ExtractFeatures(string)"/> 相同
    /// （异常类型与提示也保持一致），只是在调用方给定的句柄上读，并把读入的 head 留给升级后的整文件缓冲复用。
    /// </summary>
    private static FlashFileFeatures ReadFlashFeatures(FileStream fs, long fileSize, out byte[] headBuf)
    {
        if (fileSize < 64)
            throw new NotSupportedException("文件过小，无法进行PE格式验证");

        headBuf = new byte[(int)Math.Min(fileSize, FlashFeatureExtractor.FlashRegionSize)];
        int headRead = fs.Read(headBuf, 0, headBuf.Length);
        if (headRead < 64 || !ByteAnalysisHelper.IsPeFileHeader(headBuf.AsSpan(0, headRead)))
            throw new NotSupportedException("不支持该文件类型");

        while (headRead < headBuf.Length)
        {
            int read = fs.Read(headBuf, headRead, headBuf.Length - headRead);
            if (read == 0) break;
            headRead += read;
        }
        if (headRead < headBuf.Length) Array.Resize(ref headBuf, headRead);

        // 文件不超过一个区域时尾部窗口就是整个文件：直接复用头缓冲，与 ExtractFromBytes 的传参一致。
        if (fileSize <= FlashFeatureExtractor.FlashRegionSize)
            return FlashFeatureExtractor.ExtractFromRegions(headBuf, headBuf, fileSize);

        // 尾部窗口只有开头 BlockEntropyRegionSize 字节参与块熵统计，大文件不必读满整个区域。
        var tailBuf = new byte[FlashFeatureExtractor.BlockEntropyRegionSize];
        long tailPos = fileSize - FlashFeatureExtractor.FlashRegionSize;
        fs.Position = tailPos;
        int tailRead = fs.Read(tailBuf, 0, tailBuf.Length);
        while (tailRead < tailBuf.Length)
        {
            int read = fs.Read(tailBuf, tailRead, tailBuf.Length - tailRead);
            if (read == 0) break;
            tailRead += read;
        }
        if (tailRead < tailBuf.Length) Array.Resize(ref tailBuf, tailRead);

        return FlashFeatureExtractor.ExtractFromRegions(headBuf, tailBuf, fileSize);
    }

    /// <summary>
    /// 升级到 Pro 时的整文件缓冲：Flash 阶段读入的 <paramref name="headBuf"/> 直接作为前半段，只从它之后续读剩余字节；
    /// 文件不超过 head 时 head 就是整个文件，不再读第二次。读完核对一次长度，文件在读取期间变了（或提前读到末尾）
    /// 就退回整文件重读，结果与直接 <see cref="File.ReadAllBytes(string)"/> 一致。
    /// </summary>
    internal static byte[] ReadWholeFile(FileStream fs, byte[] headBuf, long fileSize, string filePath)
    {
        // 超过 2GB 时与整文件读入一样以 IOException 失败。
        if (fileSize > int.MaxValue)
            return File.ReadAllBytes(filePath);

        if (headBuf.Length == fileSize)
            return headBuf;

        var bytes = new byte[(int)fileSize];
        int offset = headBuf.Length;
        Buffer.BlockCopy(headBuf, 0, bytes, 0, offset);
        int remaining = (int)fileSize - offset;
        fs.Position = offset;
        while (remaining > 0)
        {
            int read = fs.Read(bytes, offset, remaining);
            if (read == 0)
                return File.ReadAllBytes(filePath);
            offset += read;
            remaining -= read;
        }

        if (fs.Length != fileSize)
            return File.ReadAllBytes(filePath);
        return bytes;
    }

    private static AdaptiveScanResult CreateResult(float probability, double fixedThreshold, double recommendedThreshold, ModelMode mode)
    {
        return new AdaptiveScanResult(
            ModelInvoker.ClassifyVerdict(probability, (float)fixedThreshold, (float)recommendedThreshold),
            probability,
            mode);
    }

    private static AdaptiveScanResult CreateSafeResult(float probability, ModelMode mode)
    {
        return new AdaptiveScanResult(ScanVerdict.Clean, probability, mode);
    }

    private static void ValidateReview(InferenceSession session)
    {
        static bool Matches(NodeMetadata node, Type type, int width) => node.IsTensor && node.ElementType == type &&
            node.Dimensions is [-1 or 1, var columns] && columns == width;

        if (session.InputMetadata.Count != 2 || session.OutputMetadata.Count != 1 ||
            !session.InputMetadata.TryGetValue("Features", out var features) || !Matches(features, typeof(float), AdaptiveReviewFeatures.FeatureCount) ||
            !session.InputMetadata.TryGetValue("Label", out var label) || !Matches(label, typeof(bool), 1) ||
            !session.OutputMetadata.TryGetValue("Probability.output", out var output) || !Matches(output, typeof(float), 1))
            throw new InvalidOperationException("Adaptive 复核模型的输入或概率输出不匹配。");
    }

    private static void ValidateDimension(InferenceSession session, int expected, string name)
    {
        int actual = ProEnsembleSession.ReadFeatureDimension(session);
        if (actual > 0 && actual != expected)
            throw new InvalidOperationException($"{name} 模型维度为 {actual}，期望 {expected}。");
    }

    public void Dispose()
    {
        _proEnsemble?.Dispose();
        _reviewSession.Dispose();
        _flashSession.Dispose();
    }
}
