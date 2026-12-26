using System.Runtime.InteropServices;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// Pro 训练端与推理端特征等价性检查（入口 --check-pro-equivalence）。
/// 训练端用 <see cref="ProHybridFeatureExtractor.ExtractFromBytes"/> 一次性提取整份 5203 维向量；
/// 推理端（Adaptive 级联）由 Standard/Flash/ProRawStat/Structural/Import 各提取器分别提取后经
/// <see cref="AdaptiveFeatureComposer.ComposePro"/> 拼接。对真实样本逐位比较两份向量，
/// 并单独比较 Flash 切片与 <see cref="FlashFeatureExtractor.ExtractFromBytes"/> 的输出，要求 0 处不一致。
/// </summary>
internal static class ProFeatureEquivalenceTests
{
    private const long LargeFileBytes = 10L * 1024 * 1024;

    public static void Run(string blackFolder, string whiteFolder, int uniformPerClass, int largePerClass, int seed)
    {
        var random = new Random(seed);
        var files = new List<(string Path, long Size, string Group)>();

        foreach ((string folder, string className) in new[] { (blackFolder, "black"), (whiteFolder, "white") })
        {
            List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                .Select(path => (path, new FileInfo(path).Length))
                .OrderBy(file => file.path, StringComparer.OrdinalIgnoreCase)
                .ToList();

            files.AddRange(Pick(all, random, uniformPerClass, _ => true, $"{className}-uniform"));
            files.AddRange(Pick(all, random, largePerClass, size => size > LargeFileBytes, $"{className}-large"));
        }

        var checkedPerGroup = new Dictionary<string, int>();
        var mismatches = new List<string>();
        int mismatchCount = 0;
        int flashCheckedCount = 0;
        int rejectedBoth = 0;

        for (int index = 0; index < files.Count; index++)
        {
            (string path, long size, string group) = files[index];
            string? difference = CompareFile(path, out bool bothRejected, out bool flashChecked);
            if (difference != null)
            {
                mismatchCount++;
                if (mismatches.Count < 20)
                    mismatches.Add($"{path} ({size} bytes, {group}): {difference}");
                continue;
            }

            checkedPerGroup[group] = checkedPerGroup.GetValueOrDefault(group) + 1;
            if (flashChecked)
                flashCheckedCount++;
            if (bothRejected)
                rejectedBoth++;

            if ((index + 1) % 100 == 0 || index + 1 == files.Count)
                Console.WriteLine($"  INFO 已比对 {index + 1}/{files.Count} 个文件");
        }

        if (mismatchCount > 0)
        {
            throw new InvalidOperationException(
                $"Pro 训练端特征与推理端组合特征不一致：{mismatchCount} 处。\n" + string.Join("\n", mismatches));
        }

        string summary = string.Join(", ", checkedPerGroup.OrderBy(pair => pair.Key).Select(pair => $"{pair.Key}={pair.Value}"));
        Console.WriteLine(
            $"PASS: Pro 训练端特征与推理端组合特征逐位一致，共 {files.Count} 个文件（{summary}），" +
            $"其中 Flash 切片逐位比对 {flashCheckedCount} 个、两边均拒绝 {rejectedBoth} 个，不一致 0 处。");
    }

    // 返回 null 表示两边的向量逐位一致（或两边以同类异常拒绝该文件）。
    private static string? CompareFile(string path, out bool bothRejected, out bool flashChecked)
    {
        bothRejected = false;
        flashChecked = false;

        byte[] bytes = File.ReadAllBytes(path);

        float[]? reference = TryExtract(
            () => ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(),
            out Exception? referenceError);

        float[]? composed;
        Exception? composedError = null;
        float[]? composedFlash = null;
        try
        {
            float[] standardFeatures = FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            composedFlash = FlashFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
            composed = AdaptiveFeatureComposer.ComposePro(bytes, standardFeatures, composedFlash);
        }
        catch (Exception ex)
        {
            composed = null;
            composedError = ex;
        }

        if (reference == null || composed == null)
        {
            if (reference == null && composed == null)
            {
                if (referenceError?.GetType() == composedError?.GetType())
                {
                    bothRejected = true;
                    return null;
                }
                return $"两边都失败但异常不同：训练端 {DescribeError(referenceError)}，推理端 {DescribeError(composedError)}";
            }
            return reference == null
                ? $"训练端拒绝（{DescribeError(referenceError)}），推理端给出 {composed!.Length} 维向量"
                : $"训练端给出 {reference.Length} 维向量，推理端拒绝（{DescribeError(composedError)}）";
        }

        if (reference.Length != composed.Length)
            return $"向量长度不一致：训练端 {reference.Length}，推理端 {composed.Length}";

        string? fullDifference = FindFirstBitDifference("Pro 向量", reference, composed);
        if (fullDifference != null)
            return fullDifference;

        float[] flashFeatures = composedFlash!;
        float[]? flashReference = TryExtract(
            () => FlashFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(),
            out Exception? flashError);
        if (flashReference == null)
            return $"Flash 提取失败：{DescribeError(flashError)}";

        if (flashFeatures.Length != FeatureSchema.FlashFeatureCount)
            return $"推理端 Flash 特征维度 {flashFeatures.Length}，期望 {FeatureSchema.FlashFeatureCount}";

        flashChecked = true;
        string? flashSliceDifference = FindFirstBitDifference(
            "Flash 切片",
            reference.AsSpan(FeatureSchema.ProFlashOffset, FeatureSchema.FlashFeatureCount),
            flashReference);
        if (flashSliceDifference != null)
            return flashSliceDifference;

        return FindFirstBitDifference("Flash 推理输入", flashFeatures, flashReference);
    }

    private static float[]? TryExtract(Func<float[]> extract, out Exception? error)
    {
        try
        {
            error = null;
            return extract();
        }
        catch (Exception ex)
        {
            error = ex;
            return null;
        }
    }

    private static string DescribeError(Exception? error)
    {
        return error == null ? "无" : $"{error.GetType().Name}: {error.Message}";
    }

    private static string? FindFirstBitDifference(string name, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        if (expected.Length != actual.Length)
            return $"{name}长度不一致：训练端 {expected.Length}，推理端 {actual.Length}";

        for (int i = 0; i < expected.Length; i++)
        {
            int expectedBits = BitConverter.SingleToInt32Bits(expected[i]);
            int actualBits = BitConverter.SingleToInt32Bits(actual[i]);
            if (expectedBits != actualBits)
                return $"{name}第 {i} 维不一致：训练端 {expected[i]:R} (0x{expectedBits:X8})，推理端 {actual[i]:R} (0x{actualBits:X8})";
        }

        return null;
    }

    private static IEnumerable<(string Path, long Size, string Group)> Pick(
        List<(string Path, long Size)> all, Random random, int count, Func<long, bool> predicate, string group)
    {
        var candidates = all.Where(file => predicate(file.Size)).ToList();
        random.Shuffle(CollectionsMarshal.AsSpan(candidates));
        return candidates.Take(count).Select(file => (file.Path, file.Size, group));
    }
}
