using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Xdows_Model_Config;

namespace Xdows_Model_Maker;

internal static class FlashPeCalibration
{
    // 保留线上对照的 20% 测试集，其后 10% 单独选择阈值。同一向量优先归测试集，其次校准集。
    internal static (List<int> Fit, List<int> Calibration, int Excluded) Split(
        FlashHoldoutSplitResult split, IReadOnlyList<FlashBinaryTrainingData> rows,
        IReadOnlyList<FileData> files, TrainingConfig config)
    {
        string Key(int i) => Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(rows[i].Features.AsSpan())));
        var reserved = split.TestIndices.Select(Key).ToHashSet();
        var fit = new List<int>();
        var calibration = new List<int>();
        foreach (int i in split.TrainIndices)
        {
            var file = files[i];
            double bucket = FlashHoldoutSplit.Bucket(file.Label ? config.BlackFolder : config.WhiteFolder, file.FilePath);
            if (bucket >= FlashHoldoutSplit.TestFraction + 0.1) fit.Add(i);
            else if (!reserved.Contains(Key(i))) calibration.Add(i);
        }
        reserved.UnionWith(calibration.Select(Key));
        fit.RemoveAll(i => reserved.Contains(Key(i)));
        foreach (var part in new[] { fit, calibration })
            if (!part.Any(i => rows[i].Label) || !part.Any(i => !rows[i].Label))
                throw new InvalidOperationException("Flash PE 拟合与独立校准集必须各自包含两类样本。");
        return (fit, calibration, split.TrainIndices.Count - fit.Count - calibration.Count);
    }

    internal static double SelectThreshold(IReadOnlyList<ThresholdEvaluationRow> calibration, TrainingConfig config)
    {
        double target = config.FlashTargetFalsePositiveRate;
        if (!double.IsFinite(target) || target < 0 || target >= 1)
            throw new ArgumentOutOfRangeException(nameof(config.FlashTargetFalsePositiveRate));
        if (calibration.Any(r => !float.IsFinite(r.Probability) || r.Probability is < 0 or > 1) ||
            !calibration.Any(r => r.Label) || !calibration.Any(r => !r.Label))
            throw new InvalidOperationException("Flash PE 校准需要有效概率及两类样本。");
        if (!config.UseCostSensitiveThreshold) return config.FlashThreshold;

        // 包含等号的判定：白样本中预算之外的最高分必须严格低于阈值，不能拆开同分组。
        var sweep = new ThresholdSweep(calibration);
        double best = config.FlashThreshold;
        double cost = double.PositiveInfinity;
        foreach (double threshold in sweep.CandidateThresholds(CostSensitiveThreshold.MinimumThreshold, config.FlashThreshold))
        {
            var metrics = sweep.Compute(threshold);
            if (metrics.FalsePositiveRate > target) continue;
            double candidate = CostSensitiveThreshold.ComputeCost(metrics, config.FalsePositiveCostRatio);
            if (candidate <= cost) (best, cost) = (threshold, candidate);
        }
        if (!double.IsFinite(cost))
            Console.WriteLine("校准集在固定判毒阈值已超出误报预算，关闭可疑区间。");
        return best;
    }
}
