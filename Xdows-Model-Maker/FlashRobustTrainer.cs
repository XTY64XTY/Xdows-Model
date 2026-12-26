using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.ML;
using Microsoft.ML.Data;
using Xdows_Model_Config;

namespace Xdows_Model_Maker;

/// <summary>
/// Flash 低误报实验候选：折外难例重加权 LightGBM。
/// <list type="number">
/// <item>弱教师做分组分层折外交叉拟合，每一行得到一个「训练时没见过这行」的预测。</item>
/// <item>按类内折外损失把难例的权重连续、有上限地抬高，再按类归一到均值 1。</item>
/// <item>用这组权重训练单个 LightGBM：树规模沿用 Flash 配置，正则更强。</item>
/// </list>
/// 权重只出现在最终拟合的训练输入里。产出的模型与 <c>ModelTrainer.BuildFlashPipeline</c> 的同型，
/// 推理使用与 Flash 相同的 128 维 Features。
/// </summary>
internal static class FlashRobustTrainer
{
    private const int DefaultSeed = 43846;
    private const string WeightColumnName = "Weight";
    private const double ProbabilityEpsilon = 1e-7;

    /// <summary>实验超参数，默认值即本候选方案；<see cref="FitDetailed"/> 可传入扫描值。</summary>
    internal sealed record RobustOptions(
        int FoldCount = 5,
        int RepeatCount = 2,
        double StartQuantile = 0.5,
        double CapQuantile = 0.995,
        double MaxUplift = 3.0,
        double TeacherIterationFraction = 0.2,
        double TeacherLeafFraction = 0.5,
        double TeacherLearningRate = 0.08,
        int TeacherMinimumExampleCountPerLeaf = 40,
        double TeacherL2Regularization = 1.0,
        double FinalL2Multiplier = 5.0,
        double FinalMinimumExampleCountPerLeafMultiplier = 2.0)
    {
        public static RobustOptions Default { get; } = new();

        /// <summary>取值范围校验；NaN 一律判为非法。</summary>
        internal void Validate()
        {
            if (FoldCount < 2)
                throw new ArgumentOutOfRangeException(nameof(FoldCount), "折数必须不小于 2。");
            if (RepeatCount < 1)
                throw new ArgumentOutOfRangeException(nameof(RepeatCount), "轮数必须不小于 1。");
            if (!(StartQuantile >= 0 && StartQuantile < CapQuantile && CapQuantile <= 1))
                throw new ArgumentOutOfRangeException(nameof(CapQuantile), "分位需满足 0 ≤ StartQuantile < CapQuantile ≤ 1。");
            if (!IsNonNegative(MaxUplift))
                throw new ArgumentOutOfRangeException(nameof(MaxUplift), "最大放大倍数必须是非负有限值。");
            if (!IsPositive(TeacherIterationFraction) || !IsPositive(TeacherLeafFraction))
                throw new ArgumentOutOfRangeException(nameof(TeacherIterationFraction), "教师规模比例必须是正有限值。");
            if (!IsPositive(TeacherLearningRate))
                throw new ArgumentOutOfRangeException(nameof(TeacherLearningRate), "教师学习率必须是正有限值。");
            if (TeacherMinimumExampleCountPerLeaf < 1)
                throw new ArgumentOutOfRangeException(nameof(TeacherMinimumExampleCountPerLeaf), "教师最小叶样本数必须不小于 1。");
            if (!IsNonNegative(TeacherL2Regularization))
                throw new ArgumentOutOfRangeException(nameof(TeacherL2Regularization), "教师 L2 必须是非负有限值。");
            if (!IsPositive(FinalL2Multiplier))
                throw new ArgumentOutOfRangeException(nameof(FinalL2Multiplier), "最终模型 L2 倍数必须是正有限值。");
            if (!IsPositive(FinalMinimumExampleCountPerLeafMultiplier))
                throw new ArgumentOutOfRangeException(nameof(FinalMinimumExampleCountPerLeafMultiplier), "最终模型最小叶样本倍数必须是正有限值。");

            static bool IsNonNegative(double value) => double.IsFinite(value) && value >= 0;
            static bool IsPositive(double value) => double.IsFinite(value) && value > 0;
        }
    }

    /// <summary>折分配结果：<see cref="Folds"/> 按「轮次 × 行数 + 行号」索引，取值 0..FoldCount-1。</summary>
    internal readonly record struct FoldPlan(int[] Folds, int FoldCount);

    /// <summary>权重形状的摘要，训练日志里能直接看出这一轮在追多少难例、追得多重。</summary>
    internal readonly record struct WeightDiagnostics(
        double WhiteStartLoss,
        double WhiteCapLoss,
        double WhiteMeanMultiplier,
        double WhiteUpliftedRatio,
        double BlackStartLoss,
        double BlackCapLoss,
        double BlackMeanMultiplier,
        double BlackUpliftedRatio,
        double MaxWeight,
        int UnusableProbabilityCount);

    /// <summary>
    /// 拟合结果与诊断。各数组的第 i 项描述传入训练行的第 <see cref="RowIndices"/>[i] 行；
    /// 按权重降序查看白样本，就是最该复核标签的那批文件。
    /// </summary>
    internal sealed record FitResult(
        ITransformer Model,
        IReadOnlyList<int> RowIndices,
        IReadOnlyList<double> OofProbability,
        IReadOnlyList<float> Weights,
        int FoldCount,
        int RepeatCount,
        double TeacherOofAuc,
        double TeacherOofTprAtTargetFalsePositiveRate,
        TimeSpan OofElapsed,
        TimeSpan FinalFitElapsed);

    /// <summary>最终模型的训练行：比 <see cref="FlashBinaryTrainingData"/> 多一列难度乘数，只在拟合时使用。</summary>
    private sealed class WeightedRow
    {
        [VectorType(FeatureSchema.FlashFeatureCount)]
        public float[] Features { get; set; } = Array.Empty<float>();

        public bool Label { get; set; }

        [ColumnName(WeightColumnName)]
        public float Weight { get; set; }
    }

    /// <summary>折分配里的一组：排序后 [Start, Start + Count) 内的行特征向量完全相同。</summary>
    private readonly record struct RowGroup(ulong Key, int Start, int Count);

    /// <summary>
    /// 用传入的训练行拟合一个 Flash LightGBM，只用这些行，不读取任何外部数据。
    /// </summary>
    /// <remarks>
    /// 返回的模型推理时只需要 <c>Features</c>。保存 .zip 与导出 ONNX 时请沿用只含 Features、Label 的输入
    /// schema（即 <see cref="FlashBinaryTrainingData"/> 的 schema，与 <c>ModelTrainer.TrainFlashModel</c> 一致）：
    /// 导出时传入 DataView 的每一列都会成为 ONNX 图输入，带上权重列会让 <c>ModelInvoker.RunProbability</c>
    /// 因缺少输入而失败。
    /// </remarks>
    public static ITransformer Fit(MLContext ml, TrainingConfig config, IReadOnlyList<FlashBinaryTrainingData> train)
        => FitCore(ml, config, train, RobustOptions.Default).Model;

    /// <summary>与 <see cref="Fit"/> 相同的拟合，另外返回折外概率、逐行权重与诊断。</summary>
    internal static FitResult FitDetailed(
        MLContext ml,
        TrainingConfig config,
        IReadOnlyList<FlashBinaryTrainingData> train,
        RobustOptions? options = null)
        => FitCore(ml, config, train, options ?? RobustOptions.Default);

    private static FitResult FitCore(
        MLContext ml,
        TrainingConfig config,
        IReadOnlyList<FlashBinaryTrainingData> train,
        RobustOptions options)
    {
        ArgumentNullException.ThrowIfNull(ml);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(train);
        options.Validate();

        int featureCount = FeatureSchema.FlashFeatureCount;
        int threads = TrainingHardware.ResolveTrainingThreadCount(config.TrainingThreadCount);
        int seed = config.RandomSeed ?? DefaultSeed;

        var rows = new List<FlashBinaryTrainingData>(train.Count);
        var rowIndices = new List<int>(train.Count);
        for (int index = 0; index < train.Count; index++)
        {
            if (train[index] is { Features: { } features } row && features.Length == featureCount)
            {
                rows.Add(row);
                rowIndices.Add(index);
            }
        }

        int skippedCount = train.Count - rows.Count;
        if (skippedCount > 0)
            Console.WriteLine($"  警告：{skippedCount} 行的特征维度不是 {featureCount}，已跳过");
        if (rows.Count == 0)
            throw new InvalidOperationException("Flash Robust 没有可用的训练行。");

        int blackCount = rows.Count(row => row.Label);
        int whiteCount = rows.Count - blackCount;
        if (blackCount == 0 || whiteCount == 0)
            throw new InvalidOperationException("Flash Robust 训练数据只有一类标签，无法训练。");

        ulong[] contentKeys = ComputeContentKeys(rows);
        FoldPlan plan = AssignFolds(rows, contentKeys, options, seed);
        int foldCount = plan.FoldCount;
        int repeatCount = options.RepeatCount;
        Console.WriteLine(
            $"  Flash Robust：样本 {rows.Count}（黑 {blackCount}，白 {whiteCount}），折外 {foldCount} 折 × {repeatCount} 轮，" +
            $"教师 {TeacherIterations(config, options)} 轮 × {TeacherLeaves(config, options)} 叶（深度 {TeacherDepth(config)}），" +
            $"最终模型 {config.FlashNumberOfIterations} 轮 × {config.FlashNumberOfLeaves} 叶，LightGBM 线程 {threads}");

        // 教师逐个顺序拟合、各用满线程：ML.NET 在数据集加载和原生训练外层持有进程级全局锁
        // （LightGbmShared.LockForMultiThreadingInside），并行起多个教师不会更快。
        var oofSum = new double[rows.Count];
        Stopwatch oofStopwatch = Stopwatch.StartNew();
        for (int repeat = 0; repeat < repeatCount; repeat++)
        {
            int repeatOffset = repeat * rows.Count;
            var heldOut = new List<int>[foldCount];
            for (int fold = 0; fold < foldCount; fold++)
                heldOut[fold] = new List<int>();
            for (int index = 0; index < rows.Count; index++)
                heldOut[plan.Folds[repeatOffset + index]].Add(index);

            for (int fold = 0; fold < foldCount; fold++)
            {
                var trainingRows = new List<FlashBinaryTrainingData>(rows.Count - heldOut[fold].Count);
                for (int index = 0; index < rows.Count; index++)
                {
                    if (plan.Folds[repeatOffset + index] != fold)
                        trainingRows.Add(rows[index]);
                }

                ITransformer teacher = BuildTeacherPipeline(ml, config, options, threads)
                    .Fit(ml.Data.LoadFromEnumerable(trainingRows));
                ScoreHeldOut(ml, teacher, rows, heldOut[fold], oofSum);
            }

            Console.WriteLine($"  折外进度：{repeat + 1}/{repeatCount}，累计 {oofStopwatch.Elapsed.TotalSeconds:F1}s");
        }

        oofStopwatch.Stop();
        var labels = new bool[rows.Count];
        var oofProbability = new double[rows.Count];
        var teacherScores = new float[rows.Count];
        for (int index = 0; index < rows.Count; index++)
        {
            labels[index] = rows[index].Label;
            // 多轮折外概率取平均：只有因为某一次切分才显得难的行会被平滑掉，各轮都难的行才是真难例。
            oofProbability[index] = oofSum[index] / repeatCount;
            teacherScores[index] = (float)oofProbability[index];
        }

        float[] weights = ComputeWeights(rows, oofProbability, options, out WeightDiagnostics weightInfo);

        double targetFalsePositiveRate = config.FlashTargetFalsePositiveRate;
        if (!double.IsFinite(targetFalsePositiveRate) || targetFalsePositiveRate <= 0 || targetFalsePositiveRate >= 1)
            targetFalsePositiveRate = 0.005;
        double teacherAuc = ProBranchHealth.ComputeAuc(teacherScores, labels);
        double teacherTpr = ProBranchHealth.ComputeTprAtFpr(teacherScores, labels, targetFalsePositiveRate);
        Console.WriteLine(
            $"  教师折外 AUC：{teacherAuc:P4}，TPR@FPR≤{targetFalsePositiveRate:P2}：{teacherTpr:P4}，" +
            $"折外阶段耗时 {oofStopwatch.Elapsed.TotalSeconds:F1}s");
        Console.WriteLine(
            $"  难例权重：白 起点损失 {weightInfo.WhiteStartLoss:F3} / 封顶损失 {weightInfo.WhiteCapLoss:F3} / " +
            $"{weightInfo.WhiteUpliftedRatio:P1} 行加权 / 平均放大 {weightInfo.WhiteMeanMultiplier:F3}；" +
            $"黑 起点损失 {weightInfo.BlackStartLoss:F3} / 封顶损失 {weightInfo.BlackCapLoss:F3} / " +
            $"{weightInfo.BlackUpliftedRatio:P1} 行加权 / 平均放大 {weightInfo.BlackMeanMultiplier:F3}；" +
            $"最大权重 {weightInfo.MaxWeight:F3}");
        if (weightInfo.UnusableProbabilityCount > 0)
            Console.WriteLine($"  警告：{weightInfo.UnusableProbabilityCount} 行的折外概率不是有限值，权重按中性处理");

        var weightedRows = new List<WeightedRow>(rows.Count);
        for (int index = 0; index < rows.Count; index++)
        {
            weightedRows.Add(new WeightedRow
            {
                Features = rows[index].Features,
                Label = rows[index].Label,
                Weight = weights[index]
            });
        }

        Stopwatch finalStopwatch = Stopwatch.StartNew();
        ITransformer model = BuildFinalPipeline(ml, config, options, threads)
            .Fit(ml.Data.LoadFromEnumerable(weightedRows));
        finalStopwatch.Stop();
        Console.WriteLine($"  最终 LightGBM 训练完成，耗时 {finalStopwatch.Elapsed.TotalSeconds:F1}s。");

        return new FitResult(
            model,
            rowIndices,
            oofProbability,
            weights,
            foldCount,
            repeatCount,
            teacherAuc,
            teacherTpr,
            oofStopwatch.Elapsed,
            finalStopwatch.Elapsed);
    }

    /// <summary>每行特征向量的内容键：SHA-256 的前 8 字节。相同特征向量得到相同键，与行序无关。</summary>
    internal static ulong[] ComputeContentKeys(IReadOnlyList<FlashBinaryTrainingData> rows)
    {
        var keys = new ulong[rows.Count];
        for (int index = 0; index < rows.Count; index++)
        {
            ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes<float>(rows[index].Features);
            keys[index] = BinaryPrimitives.ReadUInt64LittleEndian(SHA256.HashData(bytes));
        }

        return keys;
    }

    /// <summary>
    /// 分组分层折分配。同一类内，特征向量完全相同的行作为整组进入同一折：教师没见过的才是真没见过，
    /// 重复样本不会被同一向量的另一份「剧透」成易例。折号只取决于（特征内容、标签、种子、轮次），
    /// 与输入行序和数据集大小无关：行序变化或数据集增长都不改变已有行的归属。
    /// </summary>
    /// <exception cref="InvalidOperationException">某一类的互不相同的特征向量少于 2 个。</exception>
    internal static FoldPlan AssignFolds(
        IReadOnlyList<FlashBinaryTrainingData> rows,
        ulong[] contentKeys,
        RobustOptions options,
        int seed)
    {
        int rowCount = rows.Count;
        int whiteGroups = CountDistinctKeys(rows, contentKeys, label: false);
        int blackGroups = CountDistinctKeys(rows, contentKeys, label: true);
        if (whiteGroups < 2 || blackGroups < 2)
        {
            throw new InvalidOperationException(
                $"Flash Robust 折外交叉拟合要求黑、白样本各有至少 2 个互不相同的特征向量（白 {whiteGroups}，黑 {blackGroups}）。");
        }

        // 折数不超过较少一类的组数，保证每一折的训练部分都同时含有黑白两类。
        int foldCount = Math.Min(options.FoldCount, Math.Min(whiteGroups, blackGroups));
        var folds = new int[rowCount * options.RepeatCount];
        for (int repeat = 0; repeat < options.RepeatCount; repeat++)
        {
            for (int labelIndex = 0; labelIndex < 2; labelIndex++)
            {
                AssignFoldsForClass(
                    rows, contentKeys, folds, foldCount, seed, repeat, repeat * rowCount, labelIndex == 1);
            }
        }

        return new FoldPlan(folds, foldCount);
    }

    private static int CountDistinctKeys(
        IReadOnlyList<FlashBinaryTrainingData> rows,
        ulong[] contentKeys,
        bool label)
    {
        var seen = new HashSet<ulong>();
        for (int index = 0; index < rows.Count; index++)
        {
            if (rows[index].Label == label)
                seen.Add(contentKeys[index]);
        }

        return seen.Count;
    }

    private static void AssignFoldsForClass(
        IReadOnlyList<FlashBinaryTrainingData> rows,
        ulong[] contentKeys,
        int[] folds,
        int foldCount,
        int seed,
        int repeat,
        int offset,
        bool label)
    {
        var repeatKeys = new ulong[rows.Count];
        var members = new List<int>(rows.Count);
        for (int index = 0; index < rows.Count; index++)
        {
            if (rows[index].Label != label)
                continue;
            repeatKeys[index] = RepeatKey(contentKeys[index], label, seed, repeat);
            members.Add(index);
        }

        int[] sorted = members.ToArray();
        Array.Sort(sorted, (left, right) =>
        {
            int comparison = repeatKeys[left].CompareTo(repeatKeys[right]);
            return comparison != 0 ? comparison : left.CompareTo(right);
        });

        var groups = new List<RowGroup>();
        for (int position = 0; position < sorted.Length; )
        {
            int end = position + 1;
            while (end < sorted.Length && repeatKeys[sorted[end]] == repeatKeys[sorted[position]])
                end++;
            groups.Add(new RowGroup(repeatKeys[sorted[position]], position, end - position));
            position = end;
        }

        // 大组先放，依次落到当前行数最少的折（并列取折号小的）：类内各折行数接近，组不被拆开。
        RowGroup[] orderedGroups = groups.ToArray();
        Array.Sort(orderedGroups, (left, right) =>
        {
            int comparison = right.Count.CompareTo(left.Count);
            return comparison != 0 ? comparison : left.Key.CompareTo(right.Key);
        });

        var load = new int[foldCount];
        foreach (RowGroup group in orderedGroups)
        {
            int target = 0;
            for (int fold = 1; fold < foldCount; fold++)
            {
                if (load[fold] < load[target])
                    target = fold;
            }

            for (int position = group.Start; position < group.Start + group.Count; position++)
                folds[offset + sorted[position]] = target;
            load[target] += group.Count;
        }
    }

    /// <summary>把内容键与标签、种子、轮次混合成该轮的排序键：同组的行在每一轮内键相同，轮与轮之间次序不同。</summary>
    private static ulong RepeatKey(ulong contentKey, bool label, int seed, int repeat)
    {
        ulong salt = ((ulong)(uint)seed << 32) | ((ulong)(uint)repeat << 1) | (label ? 1UL : 0UL);
        return Mix64(contentKey ^ Mix64(salt));
    }

    /// <summary>splitmix64 的 64 位终结混合。</summary>
    private static ulong Mix64(ulong value)
    {
        unchecked
        {
            value ^= value >> 33;
            value *= 0xff51afd7ed558ccdUL;
            value ^= value >> 33;
            value *= 0xc4ceb9fe1a85ec53UL;
            return value ^ (value >> 33);
        }
    }

    private static void ScoreHeldOut(
        MLContext ml,
        ITransformer teacher,
        IReadOnlyList<FlashBinaryTrainingData> rows,
        IReadOnlyList<int> heldOut,
        double[] oofSum)
    {
        var scoredRows = new FlashBinaryTrainingData[heldOut.Count];
        for (int position = 0; position < heldOut.Count; position++)
            scoredRows[position] = rows[heldOut[position]];

        IDataView scored = teacher.Transform(ml.Data.LoadFromEnumerable(scoredRows));
        int taken = 0;
        foreach (ThresholdEvaluationRow row in ml.Data.CreateEnumerable<ThresholdEvaluationRow>(scored, reuseRowObject: true))
        {
            if (taken >= heldOut.Count)
                break;
            oofSum[heldOut[taken]] += row.Probability;
            taken++;
        }

        if (taken != heldOut.Count)
            throw new InvalidOperationException($"折外打分行数（{taken}）与留出行数（{heldOut.Count}）不一致。");
    }

    /// <summary>
    /// 类内折外损失 → 难度乘数。损失不高于类内 <see cref="RobustOptions.StartQuantile"/> 分位的行难度为 0，
    /// 不低于 <see cref="RobustOptions.CapQuantile"/> 分位的行难度封顶为 1，中间线性过渡；乘数为
    /// 1 + MaxUplift × 难度。封顶之上的极端行（最可能是标签噪声）不再得到更多权重。
    /// 乘数最后按类归一到均值 1，于是黑白两类的总权重之比与不加权时完全一致：类间代价仍由
    /// <see cref="TrainingConfig.ResolveWeightOfPositiveExamples"/> 决定，重加权只在类内重新分配。
    /// 折外概率不是有限值的行取中性乘数 1。
    /// </summary>
    internal static float[] ComputeWeights(
        IReadOnlyList<FlashBinaryTrainingData> rows,
        ReadOnlySpan<double> oofProbability,
        RobustOptions options,
        out WeightDiagnostics diagnostics)
    {
        int rowCount = rows.Count;
        var loss = new double[rowCount];
        int unusableCount = 0;
        for (int index = 0; index < rowCount; index++)
        {
            double probability = oofProbability[index];
            if (!double.IsFinite(probability))
            {
                loss[index] = double.NaN;
                unusableCount++;
                continue;
            }

            probability = Math.Clamp(probability, ProbabilityEpsilon, 1 - ProbabilityEpsilon);
            loss[index] = rows[index].Label ? -Math.Log(probability) : -Math.Log(1 - probability);
        }

        var multiplier = new double[rowCount];
        var weights = new float[rowCount];
        var startLoss = new double[2];
        var capLoss = new double[2];
        var meanMultiplier = new double[2];
        var upliftedRatio = new double[2];
        double maxWeight = 0;
        var classLoss = new List<double>(rowCount);
        for (int labelIndex = 0; labelIndex < 2; labelIndex++)
        {
            bool label = labelIndex == 1;
            classLoss.Clear();
            for (int index = 0; index < rowCount; index++)
            {
                if (rows[index].Label == label && !double.IsNaN(loss[index]))
                    classLoss.Add(loss[index]);
            }

            double span = 0;
            if (classLoss.Count > 0)
            {
                double[] sortedLoss = classLoss.ToArray();
                Array.Sort(sortedLoss);
                startLoss[labelIndex] = Quantile(sortedLoss, options.StartQuantile);
                capLoss[labelIndex] = Quantile(sortedLoss, options.CapQuantile);
                if (capLoss[labelIndex] - startLoss[labelIndex] > 1e-12)
                    span = capLoss[labelIndex] - startLoss[labelIndex];
            }

            double multiplierSum = 0;
            int classCount = 0;
            int upliftedCount = 0;
            for (int index = 0; index < rowCount; index++)
            {
                if (rows[index].Label != label)
                    continue;
                classCount++;
                if (span > 0 && !double.IsNaN(loss[index]))
                {
                    double difficulty = Math.Clamp((loss[index] - startLoss[labelIndex]) / span, 0, 1);
                    if (difficulty > 0)
                        upliftedCount++;
                    multiplier[index] = 1 + options.MaxUplift * difficulty;
                }
                else
                {
                    multiplier[index] = 1;
                }

                multiplierSum += multiplier[index];
            }

            meanMultiplier[labelIndex] = classCount > 0 ? multiplierSum / classCount : 1;
            upliftedRatio[labelIndex] = classCount > 0 ? upliftedCount / (double)classCount : 0;
            for (int index = 0; index < rowCount; index++)
            {
                if (rows[index].Label != label)
                    continue;
                weights[index] = (float)(multiplier[index] / meanMultiplier[labelIndex]);
                maxWeight = Math.Max(maxWeight, weights[index]);
            }
        }

        diagnostics = new WeightDiagnostics(
            startLoss[0],
            capLoss[0],
            meanMultiplier[0],
            upliftedRatio[0],
            startLoss[1],
            capLoss[1],
            meanMultiplier[1],
            upliftedRatio[1],
            maxWeight,
            unusableCount);
        return weights;
    }

    /// <summary>线性插值分位数（Hyndman-Fan 类型 7），<paramref name="sorted"/> 必须非空且已升序。</summary>
    private static double Quantile(double[] sorted, double quantile)
    {
        double position = quantile * (sorted.Length - 1);
        int lower = (int)position;
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        double fraction = position - lower;
        return sorted[lower] + (sorted[upper] - sorted[lower]) * fraction;
    }

    private static int TeacherIterations(TrainingConfig config, RobustOptions options)
        => Math.Max(1, (int)Math.Round(config.FlashNumberOfIterations * options.TeacherIterationFraction));

    private static int TeacherLeaves(TrainingConfig config, RobustOptions options)
        => Math.Max(2, (int)Math.Round(config.FlashNumberOfLeaves * options.TeacherLeafFraction));

    private static int TeacherDepth(TrainingConfig config)
        => config.FlashMaximumTreeDepth > 1 ? config.FlashMaximumTreeDepth - 1 : config.FlashMaximumTreeDepth;

    private static int FinalMinimumExampleCountPerLeaf(TrainingConfig config, RobustOptions options)
        => Math.Max(1, (int)Math.Round(config.FlashMinimumExampleCountPerLeaf * options.FinalMinimumExampleCountPerLeafMultiplier));

    /// <summary>
    /// 教师不带逐行权重，其余口径（代价权重、种子、确定性）与最终模型一致，保证「难」是按最终模型
    /// 自己的损失度量出来的。教师刻意比最终模型小得多：它报出的难例是更强的最终模型大概率能修正的，
    /// 而不是只有标签噪声才解释得通的极端样本。
    /// </summary>
    private static IEstimator<ITransformer> BuildTeacherPipeline(
        MLContext ml,
        TrainingConfig config,
        RobustOptions options,
        int threads)
    {
        var trainerOptions = new Microsoft.ML.Trainers.LightGbm.LightGbmBinaryTrainer.Options
        {
            LabelColumnName = nameof(FlashBinaryTrainingData.Label),
            FeatureColumnName = nameof(FlashBinaryTrainingData.Features),
            ExampleWeightColumnName = null,
            LearningRate = options.TeacherLearningRate,
            NumberOfLeaves = TeacherLeaves(config, options),
            MinimumExampleCountPerLeaf = Math.Max(1, options.TeacherMinimumExampleCountPerLeaf),
            NumberOfIterations = TeacherIterations(config, options),
            NumberOfThreads = threads,
            ForceColumnWise = config.ForceColumnWiseHistogram,
            WeightOfPositiveExamples = config.ResolveWeightOfPositiveExamples(),
            Deterministic = true,
            Seed = config.RandomSeed,
            Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
            {
                L1Regularization = config.FlashL1Regularization,
                L2Regularization = options.TeacherL2Regularization,
                MaximumTreeDepth = TeacherDepth(config)
            }
        };

        return ml.BinaryClassification.Trainers.LightGbm(trainerOptions);
    }

    /// <summary>
    /// 最终模型：迭代数、叶数、深度沿用 Flash 配置，它们决定 ONNX 的树规模与推理耗时，保持与基线同量级；
    /// 难例权重放大了小叶子的有效权重，所以同步提高 L2 与最小叶样本数。
    /// </summary>
    private static IEstimator<ITransformer> BuildFinalPipeline(
        MLContext ml,
        TrainingConfig config,
        RobustOptions options,
        int threads)
    {
        var trainerOptions = new Microsoft.ML.Trainers.LightGbm.LightGbmBinaryTrainer.Options
        {
            LabelColumnName = nameof(WeightedRow.Label),
            FeatureColumnName = nameof(WeightedRow.Features),
            ExampleWeightColumnName = WeightColumnName,
            LearningRate = config.FlashLearningRate,
            NumberOfLeaves = config.FlashNumberOfLeaves,
            MinimumExampleCountPerLeaf = FinalMinimumExampleCountPerLeaf(config, options),
            NumberOfIterations = config.FlashNumberOfIterations,
            NumberOfThreads = threads,
            ForceColumnWise = config.ForceColumnWiseHistogram,
            WeightOfPositiveExamples = config.ResolveWeightOfPositiveExamples(),
            Deterministic = true,
            Seed = config.RandomSeed,
            Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
            {
                L1Regularization = config.FlashL1Regularization,
                L2Regularization = config.FlashL2Regularization * options.FinalL2Multiplier,
                MaximumTreeDepth = config.FlashMaximumTreeDepth
            }
        };

        return ml.BinaryClassification.Trainers.LightGbm(trainerOptions);
    }
}
