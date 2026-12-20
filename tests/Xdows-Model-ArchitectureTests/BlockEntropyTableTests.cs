using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// 块熵查表的单元级检查（入口 --check-block-entropy-table）。
/// <see cref="ByteAnalysisHelper.ComputeBlockEntropy"/> 把满块（256 / 4096 字节）里的 p * log2(p) 换成了按计数查表。
/// 这里把原公式原样抄写一遍作为参照（不调用被测代码里的任何熵函数），断言：
/// 两张表的每一项、各种长度与分布的字节数组的每一个块、<see cref="FeatureExtractor.ExtractFromBytes"/> 输出的全部块熵特征，
/// 都与参照逐位一致；不满的尾块、全零块、单一字节块也在覆盖范围内。
/// </summary>
internal static class BlockEntropyTableTests
{
    private const int BlockEntropyRegionSize = 128 * 1024;

    public static void Run()
    {
        var random = new Random(20261220);

        // 两张表逐项：只有一个非零计数 c 时熵就是 -(p * log2(p))，逐位等于原公式。
        long tableChecks = 0;
        Span<long> tableCounts = stackalloc long[256];
        foreach (int blockSize in new[] { 256, 4096 })
        {
            for (int count = 1; count <= blockSize; count++)
            {
                tableCounts.Clear();
                tableCounts[count % 256] = count;
                ExpectBits(ReferenceEntropy(tableCounts, blockSize), ByteAnalysisHelper.ComputeBlockEntropy(tableCounts, blockSize, blockSize),
                    $"块大小 {blockSize} 计数 {count}");
                tableChecks++;
            }
        }

        // 长度覆盖空数组、不足一块、恰好多块、整数倍及 ±1、128KB 块熵区域边界，外加 300 个随机长度。
        List<int> lengths =
        [
            0, 1, 63, 64, 255, 256, 257, 511, 512, 513, 4095, 4096, 4097, 8191, 8192, 8193,
            BlockEntropyRegionSize - 1, BlockEntropyRegionSize, BlockEntropyRegionSize + 1,
            BlockEntropyRegionSize + 255, BlockEntropyRegionSize + 4095, 300_001
        ];
        lengths.AddRange(Enumerable.Range(0, 300).Select(_ => random.Next(0, 200_000)));

        string[] kinds = ["uniform", "zeros", "same", "narrow", "text", "sparse", "skewed"];
        long blockChecks = 0, regionChecks = 0, featureChecks = 0;
        foreach (string kind in kinds)
        {
            foreach (int length in lengths)
            {
                byte[] data = Create(kind, length, random);
                foreach (int blockSize in new[] { 256, 4096 })
                    CheckBlocks(data, blockSize, ref blockChecks);
                CheckRegion(data, ref regionChecks);
                CheckStandardFeatures(data, ref featureChecks);
            }
        }

        Console.WriteLine(
            $"PASS: 块熵查表与原公式逐位一致（表项 {tableChecks} 个；{kinds.Length} 种分布 × {lengths.Count} 种长度：" +
            $"单块 {blockChecks} 次，区域块熵 {regionChecks} 个，Standard 块熵特征 {featureChecks} 个）。");
    }

    // 原公式原样抄写，作为独立参照。
    private static double ReferenceEntropy(ReadOnlySpan<long> counts, int totalBytes)
    {
        double entropy = 0;
        for (int i = 0; i < 256; i++)
        {
            long count = counts[i];
            if (count > 0)
            {
                double p = (double)count / totalBytes;
                entropy -= p * Math.Log2(p);
            }
        }
        return entropy;
    }

    private static void CheckBlocks(byte[] data, int blockSize, ref long checks)
    {
        Span<long> counts = stackalloc long[256];
        counts.Clear();
        for (int start = 0; start < data.Length; start += blockSize)
        {
            int size = Math.Min(blockSize, data.Length - start);
            counts.Clear();
            for (int i = start; i < start + size; i++)
                counts[data[i]]++;

            string scenario = $"{data.Length} 字节的块 {start / blockSize}（块大小 {blockSize}，实际 {size}）";
            ExpectBits(ReferenceEntropy(counts, size), ByteAnalysisHelper.ComputeBlockEntropy(counts, blockSize, size), scenario);
            ExpectBits(ReferenceEntropy(counts, size), ByteAnalysisHelper.ComputeEntropy(counts, size), scenario + " ComputeEntropy");
            checks++;
        }

        // 不是 256 / 4096 的块大小没有表，必须原样回落到原公式。
        if (data.Length >= 300)
        {
            counts.Clear();
            for (int i = 0; i < 300; i++)
                counts[data[i]]++;
            ExpectBits(ReferenceEntropy(counts, 300), ByteAnalysisHelper.ComputeBlockEntropy(counts, 300, 300), "块大小 300");
            ExpectBits(ReferenceEntropy(counts, 300), ByteAnalysisHelper.ComputeBlockEntropy(counts, 4096, 300), "块大小 4096 的不满块");
        }
    }

    // ComputeBlockEntropyStats 的 min/max/mean/var 与按原公式逐块结算的参照逐位一致（含不满的尾块与空区域）。
    private static void CheckRegion(byte[] data, ref long checks)
    {
        Span<long> blockCounts = stackalloc long[256];
        foreach ((int blockSize, int maxRegionSize) in new[]
                 {
                     (4096, BlockEntropyRegionSize), (4096, 5000), (256, 1000), (256, 0), (4096, 4096), (4096, 4097)
                 })
        {
            int analysisLength = Math.Min(data.Length, maxRegionSize);
            double minEntropy = 0, maxEntropy = 0, meanEntropy = 0, variance = 0;
            if (analysisLength > 0)
            {
                int numBlocks = (analysisLength + blockSize - 1) / blockSize;
                double min = double.MaxValue, max = double.MinValue, total = 0, totalSq = 0;
                for (int blockIdx = 0; blockIdx < numBlocks; blockIdx++)
                {
                    int start = blockIdx * blockSize;
                    int end = Math.Min(start + blockSize, analysisLength);
                    blockCounts.Clear();
                    for (int i = start; i < end; i++)
                        blockCounts[data[i]]++;

                    double blockEnt = ReferenceEntropy(blockCounts, end - start);
                    if (blockEnt < min) min = blockEnt;
                    if (blockEnt > max) max = blockEnt;
                    total += blockEnt;
                    totalSq += blockEnt * blockEnt;
                }

                minEntropy = min;
                maxEntropy = max;
                meanEntropy = total / numBlocks;
                double var = (totalSq / numBlocks) - (meanEntropy * meanEntropy);
                variance = var < 0 ? 0 : var;
            }

            ByteAnalysisHelper.ComputeBlockEntropyStats(data, blockSize, maxRegionSize,
                out double actualMin, out double actualMax, out double actualMean, out double actualVar);
            string scenario = $"{data.Length} 字节，块大小 {blockSize}，区域 {maxRegionSize}";
            ExpectBits(minEntropy, actualMin, scenario + " min");
            ExpectBits(maxEntropy, actualMax, scenario + " max");
            ExpectBits(meanEntropy, actualMean, scenario + " mean");
            ExpectBits(variance, actualVar, scenario + " var");
            checks += 4;
        }
    }

    // Standard 特征里的整文件 256 字节块熵（8 个）与头部 4096 字节块熵（4 个）都必须与参照逐位一致。
    private static void CheckStandardFeatures(byte[] data, ref long checks)
    {
        FileFeatures actual = FeatureExtractor.ExtractFromBytes(data);
        string scenario = $"{data.Length} 字节的 Standard 块熵特征";

        const int blockSize = 256;
        int numBlocks = (data.Length + blockSize - 1) / blockSize;
        double minEntropy = 0, maxEntropy = 0, meanEntropy = 0, variance = 0, minPosition = 0, maxPosition = 0, first = 0, last = 0;
        if (numBlocks > 0)
        {
            double min = double.MaxValue, max = double.MinValue, total = 0, totalSq = 0;
            int minIdx = 0, maxIdx = 0;
            Span<long> counts = stackalloc long[256];
            for (int blockIdx = 0; blockIdx < numBlocks; blockIdx++)
            {
                int start = blockIdx * blockSize;
                int end = Math.Min(start + blockSize, data.Length);
                counts.Clear();
                for (int i = start; i < end; i++)
                    counts[data[i]]++;

                double blockEnt = ReferenceEntropy(counts, end - start);
                if (blockIdx == 0) first = blockEnt;
                if (blockIdx == numBlocks - 1) last = blockEnt;
                if (blockEnt < min)
                {
                    min = blockEnt;
                    minIdx = blockIdx;
                }
                if (blockEnt > max)
                {
                    max = blockEnt;
                    maxIdx = blockIdx;
                }
                total += blockEnt;
                totalSq += blockEnt * blockEnt;
            }

            minEntropy = min;
            maxEntropy = max;
            meanEntropy = total / numBlocks;
            double var = (totalSq / numBlocks) - (meanEntropy * meanEntropy);
            variance = var < 0 ? 0 : var;
            minPosition = numBlocks > 1 ? (double)minIdx / (numBlocks - 1) : 0;
            maxPosition = numBlocks > 1 ? (double)maxIdx / (numBlocks - 1) : 0;
        }

        ExpectBits(minEntropy, actual.MinBlockEntropy, scenario + " MinBlockEntropy");
        ExpectBits(maxEntropy, actual.MaxBlockEntropy, scenario + " MaxBlockEntropy");
        ExpectBits(meanEntropy, actual.MeanBlockEntropy, scenario + " MeanBlockEntropy");
        ExpectBits(variance, actual.BlockEntropyVariance, scenario + " BlockEntropyVariance");
        ExpectBits(minPosition, actual.MinEntropyBlockPosition, scenario + " MinEntropyBlockPosition");
        ExpectBits(maxPosition, actual.MaxEntropyBlockPosition, scenario + " MaxEntropyBlockPosition");
        ExpectBits(first, actual.FirstBlockEntropy, scenario + " FirstBlockEntropy");
        ExpectBits(last, actual.LastBlockEntropy, scenario + " LastBlockEntropy");
        checks += 8;
    }

    private static void ExpectBits(double expected, double actual, string scenario)
    {
        if (BitConverter.DoubleToUInt64Bits(expected) != BitConverter.DoubleToUInt64Bits(actual))
        {
            throw new InvalidOperationException(
                $"{scenario}: 查表结果 {actual:R}（0x{BitConverter.DoubleToUInt64Bits(actual):X16}）" +
                $"与原公式 {expected:R}（0x{BitConverter.DoubleToUInt64Bits(expected):X16}）不逐位一致。");
        }
    }

    private const string TextAlphabet = "The quick brown fox jumps over the lazy dog 0123456789";

    // 不同分布让每个块里出现的计数模式各不相同：取值个数从 1 到 256 都有。
    private static byte[] Create(string kind, int length, Random random)
    {
        var data = new byte[length];
        for (int i = 0; i < length; i++)
        {
            data[i] = kind switch
            {
                "zeros" => (byte)0,
                "same" => (byte)0xA5,
                "narrow" => (byte)random.Next(0, 16),
                "text" => (byte)TextAlphabet[random.Next(0, TextAlphabet.Length)],
                "sparse" => random.Next(0, 10) == 0 ? (byte)random.Next(1, 256) : (byte)0,
                "skewed" => (byte)Math.Min(255, (int)(-Math.Log(random.NextDouble() + 1e-12) * 12)),
                _ => (byte)random.Next(0, 256)
            };
        }

        return data;
    }
}
