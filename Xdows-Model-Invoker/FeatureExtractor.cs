using System.Runtime.CompilerServices;
using Xdows_Model_Config;

namespace Xdows_Model_Invoker;

internal static class ByteAnalysisHelper
{
    public static bool IsPeFile(byte[] bytes)
    {
        if (bytes.Length < 2 || bytes[0] != 'M' || bytes[1] != 'Z')
            return false;

        if (bytes.Length < 64)
            return false;

        int peOffset = BitConverter.ToInt32(bytes, 60);
        if (peOffset < 0 || peOffset + 4 > bytes.Length)
            return false;

        return bytes[peOffset] == 'P' && bytes[peOffset + 1] == 'E';
    }

    public static bool IsPeFileHeader(ReadOnlySpan<byte> header)
    {
        if (header.Length < 2 || header[0] != 'M' || header[1] != 'Z')
            return false;

        if (header.Length < 64)
            return false;

        int peOffset = BitConverter.ToInt32(header.Slice(60, 4));
        if (peOffset < 0 || peOffset + 4 > header.Length)
            return false;

        return header[peOffset] == 'P' && header[peOffset + 1] == 'E';
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsWhitespace(byte b) => b is 9 or 10 or 13 or 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPrintable(byte b) => b is >= 32 and <= 126;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsLetter(byte b) => b is >= 65 and <= 90 or >= 97 and <= 122;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsDigit(byte b) => b is >= 48 and <= 57;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsHighByte(byte b) => b >= 0x80;

    public static void ComputeCommonStats(byte[] bytes, long[] byteCounts,
        out int printableCount, out int controlCount, out int whitespaceCount,
        out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount)
    {
        printableCount = 0;
        controlCount = 0;
        whitespaceCount = 0;
        letterCount = 0;
        digitCount = 0;
        maxZeroRun = 0;
        highByteCount = 0;
        int currentZeroRun = 0;

        foreach (var b in bytes)
        {
            byteCounts[b]++;

            if (IsHighByte(b))
                highByteCount++;

            if (IsWhitespace(b))
                whitespaceCount++;

            if (IsPrintable(b))
            {
                printableCount++;
                if (IsLetter(b))
                    letterCount++;
                else if (IsDigit(b))
                    digitCount++;
            }
            else
            {
                controlCount++;
            }

            if (b == 0)
            {
                currentZeroRun++;
                if (currentZeroRun > maxZeroRun)
                    maxZeroRun = currentZeroRun;
            }
            else
            {
                currentZeroRun = 0;
            }
        }
    }

    public static void ComputeCommonStatsSpan(ReadOnlySpan<byte> bytes, Span<long> byteCounts,
        out int printableCount, out int controlCount, out int whitespaceCount,
        out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount,
        out int zeroRunCount, out long totalZeroRunLength)
    {
        ComputeCommonStatsSpan(bytes, byteCounts, out printableCount, out controlCount, out whitespaceCount,
            out letterCount, out digitCount, out maxZeroRun, out highByteCount,
            out zeroRunCount, out totalZeroRunLength, out _, out _, out _);
    }

    internal static readonly byte[] ByteClass = CreateByteClass();

    private static byte[] CreateByteClass()
    {
        var classes = new byte[256];
        for (int i = 0; i < 256; i++)
        {
            byte b = (byte)i;
            byte c = 0;
            if (b >= 0x80) c |= 0x01;
            if (b is 9 or 10 or 13 or 32) c |= 0x02;
            if (b is >= 32 and <= 126)
            {
                c |= 0x04;
                if (b is >= 65 and <= 90 or >= 97 and <= 122) c |= 0x08;
                else if (b is >= 48 and <= 57) c |= 0x10;
            }
            classes[i] = c;
        }
        return classes;
    }

    public static void ComputeCommonStatsSpan(ReadOnlySpan<byte> bytes, Span<long> byteCounts,
        out int printableCount, out int controlCount, out int whitespaceCount,
        out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount,
        out int zeroRunCount, out long totalZeroRunLength,
        out int maxNonZeroRun, out long totalNonZeroRunLength, out int nonZeroRunCount)
    {
        printableCount = 0;
        controlCount = 0;
        whitespaceCount = 0;
        letterCount = 0;
        digitCount = 0;
        maxZeroRun = 0;
        highByteCount = 0;
        zeroRunCount = 0;
        totalZeroRunLength = 0;
        maxNonZeroRun = 0;
        totalNonZeroRunLength = 0;
        nonZeroRunCount = 0;
        int currentZeroRun = 0;
        int currentNonZeroRun = 0;

        ReadOnlySpan<byte> clsSpan = ByteClass;
        for (int i = 0; i < bytes.Length; i++)
        {
            byte b = bytes[i];
            byteCounts[b]++;

            byte cls = clsSpan[b];
            highByteCount += cls & 1;
            whitespaceCount += (cls >> 1) & 1;
            int printable = (cls >> 2) & 1;
            printableCount += printable;
            controlCount += printable ^ 1;
            letterCount += (cls >> 3) & printable;
            digitCount += (cls >> 4) & printable;

            if (b == 0)
            {
                if (currentNonZeroRun > 0)
                {
                    nonZeroRunCount++;
                    totalNonZeroRunLength += currentNonZeroRun;
                    if (currentNonZeroRun > maxNonZeroRun)
                        maxNonZeroRun = currentNonZeroRun;
                    currentNonZeroRun = 0;
                }
                currentZeroRun++;
                if (currentZeroRun > maxZeroRun)
                    maxZeroRun = currentZeroRun;
            }
            else
            {
                if (currentZeroRun > 0)
                {
                    zeroRunCount++;
                    totalZeroRunLength += currentZeroRun;
                    currentZeroRun = 0;
                }
                currentNonZeroRun++;
            }
        }

        if (currentZeroRun > 0)
        {
            zeroRunCount++;
            totalZeroRunLength += currentZeroRun;
        }

        if (currentNonZeroRun > 0)
        {
            nonZeroRunCount++;
            totalNonZeroRunLength += currentNonZeroRun;
            if (currentNonZeroRun > maxNonZeroRun)
                maxNonZeroRun = currentNonZeroRun;
        }
    }

    /// <summary>
    /// 单遍同时计算全局字节统计与 256 字节块熵统计，避免对同一文件扫描两遍。
    /// 块熵的数学语义与 <c>ExtractBlockEntropyOptimized</c> 完全一致：
    /// 每个 256 字节块（最后一块可能更短）结算一次熵，并汇总 min/max/mean/方差/位置。
    /// </summary>
    public static void ComputeCommonStatsSpanWithBlockEntropy(ReadOnlySpan<byte> bytes, Span<long> byteCounts,
        out int printableCount, out int controlCount, out int whitespaceCount,
        out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount,
        out int zeroRunCount, out long totalZeroRunLength,
        out int maxNonZeroRun, out long totalNonZeroRunLength, out int nonZeroRunCount,
        out BlockEntropyResult blockEntropy)
    {
        printableCount = 0;
        controlCount = 0;
        whitespaceCount = 0;
        letterCount = 0;
        digitCount = 0;
        maxZeroRun = 0;
        highByteCount = 0;
        zeroRunCount = 0;
        totalZeroRunLength = 0;
        maxNonZeroRun = 0;
        totalNonZeroRunLength = 0;
        nonZeroRunCount = 0;
        int currentZeroRun = 0;
        int currentNonZeroRun = 0;

        const int blockSize = 256;
        int numBlocks = (bytes.Length + blockSize - 1) / blockSize;
        if (numBlocks == 0)
        {
            blockEntropy = new BlockEntropyResult(0, 0, 0, 0, 0, 0, 0, 0);
        }
        else
        {
            Span<long> blockByteCounts = stackalloc long[256];
            double minEntropy = double.MaxValue;
            double maxEntropy = double.MinValue;
            double totalEntropy = 0;
            double totalEntropySquared = 0;
            int minEntropyBlockIdx = 0;
            int maxEntropyBlockIdx = 0;
            double firstBlockEntropy = 0;
            double lastBlockEntropy = 0;
            int blockIdx = 0;
            int blockStart = 0;

            ReadOnlySpan<byte> clsSpan = ByteClass;
            for (int i = 0; i < bytes.Length; i++)
            {
                byte b = bytes[i];
                byteCounts[b]++;

                byte cls = clsSpan[b];
                highByteCount += cls & 1;
                whitespaceCount += (cls >> 1) & 1;
                int printable = (cls >> 2) & 1;
                printableCount += printable;
                controlCount += printable ^ 1;
                letterCount += (cls >> 3) & printable;
                digitCount += (cls >> 4) & printable;

                if (b == 0)
                {
                    if (currentNonZeroRun > 0)
                    {
                        nonZeroRunCount++;
                        totalNonZeroRunLength += currentNonZeroRun;
                        if (currentNonZeroRun > maxNonZeroRun)
                            maxNonZeroRun = currentNonZeroRun;
                        currentNonZeroRun = 0;
                    }
                    currentZeroRun++;
                    if (currentZeroRun > maxZeroRun)
                        maxZeroRun = currentZeroRun;
                }
                else
                {
                    if (currentZeroRun > 0)
                    {
                        zeroRunCount++;
                        totalZeroRunLength += currentZeroRun;
                        currentZeroRun = 0;
                    }
                    currentNonZeroRun++;
                }

                blockByteCounts[b]++;
                if ((i + 1) % blockSize == 0 || i == bytes.Length - 1)
                {
                    int currentBlockSize = i - blockStart + 1;
                    double blockEntropyValue = ComputeBlockEntropy(blockByteCounts, blockSize, currentBlockSize);

                    if (blockIdx == 0) firstBlockEntropy = blockEntropyValue;
                    if (blockIdx == numBlocks - 1) lastBlockEntropy = blockEntropyValue;
                    if (blockEntropyValue < minEntropy)
                    {
                        minEntropy = blockEntropyValue;
                        minEntropyBlockIdx = blockIdx;
                    }
                    if (blockEntropyValue > maxEntropy)
                    {
                        maxEntropy = blockEntropyValue;
                        maxEntropyBlockIdx = blockIdx;
                    }
                    totalEntropy += blockEntropyValue;
                    totalEntropySquared += blockEntropyValue * blockEntropyValue;

                    blockIdx++;
                    blockStart = i + 1;
                    blockByteCounts.Clear();
                }
            }

            double meanEntropy = totalEntropy / numBlocks;
            double variance = (totalEntropySquared / numBlocks) - (meanEntropy * meanEntropy);
            if (variance < 0) variance = 0;

            blockEntropy = new BlockEntropyResult(
                minEntropy,
                maxEntropy,
                meanEntropy,
                variance,
                numBlocks > 1 ? (double)minEntropyBlockIdx / (numBlocks - 1) : 0,
                numBlocks > 1 ? (double)maxEntropyBlockIdx / (numBlocks - 1) : 0,
                firstBlockEntropy,
                lastBlockEntropy);
        }

        if (currentZeroRun > 0)
        {
            zeroRunCount++;
            totalZeroRunLength += currentZeroRun;
        }

        if (currentNonZeroRun > 0)
        {
            nonZeroRunCount++;
            totalNonZeroRunLength += currentNonZeroRun;
            if (currentNonZeroRun > maxNonZeroRun)
                maxNonZeroRun = currentNonZeroRun;
        }
    }

    public static double ComputeEntropy(Span<long> byteCounts, int totalBytes)
    {
        double entropy = 0;
        for (int i = 0; i < 256; i++)
        {
            long count = byteCounts[i];
            if (count > 0)
            {
                double p = (double)count / totalBytes;
                entropy -= p * Math.Log2(p);
            }
        }
        return entropy;
    }

    // 定长块（256 或 4096 字节）的熵项 p * log2(p) 只取决于计数，按块大小预先用同一表达式算好查表。
    private static readonly double[] EntropyTerms256 = CreateEntropyTerms(256);
    private static readonly double[] EntropyTerms4096 = CreateEntropyTerms(4096);

    private static double[] CreateEntropyTerms(int blockSize)
    {
        var terms = new double[blockSize + 1];
        for (int count = 1; count <= blockSize; count++)
        {
            double p = (double)count / blockSize;
            terms[count] = p * Math.Log2(p);
        }
        return terms;
    }

    /// <summary>
    /// 块熵：块是满的（<paramref name="currentBlockSize"/> 等于定长 <paramref name="blockSize"/>，256 或 4096）时
    /// 每一项直接查表，省掉每个块里上百次 log2；求和顺序与 <see cref="ComputeEntropy"/> 相同，结果逐位一致。
    /// 不满的尾块或其它块大小原样走 <see cref="ComputeEntropy"/>。
    /// </summary>
    public static double ComputeBlockEntropy(Span<long> byteCounts, int blockSize, int currentBlockSize)
    {
        double[]? terms = currentBlockSize == blockSize
            ? blockSize == 256 ? EntropyTerms256 : blockSize == 4096 ? EntropyTerms4096 : null
            : null;
        if (terms == null)
            return ComputeEntropy(byteCounts, currentBlockSize);

        double entropy = 0;
        for (int i = 0; i < 256; i++)
        {
            long count = byteCounts[i];
            if (count > 0)
                entropy -= terms[count];
        }
        return entropy;
    }

    public static void ComputeStatsSummary(Span<long> byteCounts, int totalBytes,
        out int uniqueBytes, out double mostCommonByteRatio, out double zeroByteRatio)
    {
        uniqueBytes = 0;
        long maxCount = 0;
        for (int i = 0; i < 256; i++)
        {
            if (byteCounts[i] > 0)
                uniqueBytes++;
            if (byteCounts[i] > maxCount)
                maxCount = byteCounts[i];
        }
        mostCommonByteRatio = (double)maxCount / totalBytes;
        zeroByteRatio = (double)byteCounts[0] / totalBytes;
    }

    public static void ComputeByteMoments(Span<long> byteCounts, int totalBytes,
        out double mean, out double variance, out double skewness, out double kurtosis)
    {
        mean = 0;
        for (int i = 0; i < 256; i++)
            mean += i * (double)byteCounts[i] / totalBytes;

        variance = 0;
        double m3 = 0;
        double m4 = 0;
        for (int i = 0; i < 256; i++)
        {
            double p = (double)byteCounts[i] / totalBytes;
            double diff = i - mean;
            double diff2 = diff * diff;
            variance += diff2 * p;
            m3 += diff2 * diff * p;
            m4 += diff2 * diff2 * p;
        }

        double stdDev = Math.Sqrt(variance);
        skewness = stdDev > 0 ? m3 / (stdDev * stdDev * stdDev) : 0;
        kurtosis = variance > 0 ? m4 / (variance * variance) - 3 : 0;
    }

    public static unsafe double ComputeRegionEntropy(ReadOnlySpan<byte> bytes, int start, int length)
    {
        int actualLength = Math.Min(length, bytes.Length - start);
        if (actualLength <= 0) return 0;

        Span<long> counts = stackalloc long[256];
        counts.Clear();

        fixed (byte* pBytes = bytes)
        {
            byte* p = pBytes + start;
            byte* end = p + actualLength;
            while (p < end)
                counts[*p++]++;
        }

        return ComputeEntropy(counts, actualLength);
    }

    public static void ComputeByteHistogram32(Span<long> byteCounts, int totalBytes, float[] histogram32)
    {
        for (int bin = 0; bin < 32; bin++)
        {
            long sum = 0;
            for (int j = 0; j < 8; j++)
                sum += byteCounts[bin * 8 + j];
            histogram32[bin] = totalBytes > 0 ? (float)sum / totalBytes : 0f;
        }
    }

    public static void ComputeByteRangeRatios(Span<long> byteCounts, int totalBytes,
        out double lowByteRatio, out double printableAsciiRatio, out double extendedAsciiRatio)
    {
        if (totalBytes == 0)
        {
            lowByteRatio = printableAsciiRatio = extendedAsciiRatio = 0;
            return;
        }

        long lowBytes = 0;
        for (int i = 0x00; i <= 0x1F; i++) lowBytes += byteCounts[i];

        long printableAscii = 0;
        for (int i = 0x20; i <= 0x7E; i++) printableAscii += byteCounts[i];

        long extendedAscii = 0;
        for (int i = 0x80; i <= 0xFF; i++) extendedAscii += byteCounts[i];

        lowByteRatio = (double)lowBytes / totalBytes;
        printableAsciiRatio = (double)printableAscii / totalBytes;
        extendedAsciiRatio = (double)extendedAscii / totalBytes;
    }

    public static void ComputeBlockEntropyStats(ReadOnlySpan<byte> regionBytes, int blockSize, int maxRegionSize,
        out double minEntropy, out double maxEntropy, out double meanEntropy, out double variance)
    {
        minEntropy = double.MaxValue;
        maxEntropy = double.MinValue;
        meanEntropy = 0;
        variance = 0;

        int analysisLen = Math.Min(regionBytes.Length, maxRegionSize);
        if (analysisLen <= 0) { minEntropy = maxEntropy = 0; return; }

        int numBlocks = (analysisLen + blockSize - 1) / blockSize;
        Span<long> blockCounts = stackalloc long[256];
        double totalEntropy = 0;
        double totalEntropySq = 0;

        for (int blockIdx = 0; blockIdx < numBlocks; blockIdx++)
        {
            int start = blockIdx * blockSize;
            int end = Math.Min(start + blockSize, analysisLen);
            int currentBlockSize = end - start;

            blockCounts.Clear();
            for (int i = start; i < end; i++)
                blockCounts[regionBytes[i]]++;

            double blockEnt = ComputeBlockEntropy(blockCounts, blockSize, currentBlockSize);

            if (blockEnt < minEntropy) minEntropy = blockEnt;
            if (blockEnt > maxEntropy) maxEntropy = blockEnt;
            totalEntropy += blockEnt;
            totalEntropySq += blockEnt * blockEnt;
        }

        meanEntropy = totalEntropy / numBlocks;
        double var = (totalEntropySq / numBlocks) - (meanEntropy * meanEntropy);
        variance = var < 0 ? 0 : var;
    }
}

/// <summary>
/// 256 字节块熵统计的汇总结果，与 <c>ExtractBlockEntropyOptimized</c> 的输出一一对应。
/// </summary>
internal readonly record struct BlockEntropyResult(
    double MinEntropy,
    double MaxEntropy,
    double MeanEntropy,
    double Variance,
    double MinPosition,
    double MaxPosition,
    double FirstEntropy,
    double LastEntropy);

public class FeatureExtractor
{
    public static FileFeatures ExtractFeatures(string filePath)
    {
        var bytes = File.ReadAllBytes(filePath);
        return ExtractFromBytes(bytes);
    }

    public static async Task<FileFeatures> ExtractFeaturesAsync(string filePath)
    {
        var bytes = await File.ReadAllBytesAsync(filePath);
        return ExtractFromBytes(bytes);
    }

    public static FileFeatures ExtractFromBytes(byte[] bytes)
    {
        var features = new FileFeatures { FileSize = bytes.Length };

        if (bytes.Length == 0)
            return features;

        Span<long> byteCounts = stackalloc long[256];
        ByteAnalysisHelper.ComputeCommonStatsSpanWithBlockEntropy(bytes, byteCounts,
            out int printableCount, out int controlCount, out int whitespaceCount,
            out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount,
            out int zeroRunCount, out long totalZeroRunLength,
            out int maxNonZeroRun, out long totalNonZeroRunLength, out int nonZeroRunCount,
            out BlockEntropyResult blockEntropy);

        int uniqueBytes = 0;
        long maxCount = 0, minCount = long.MaxValue;
        int mostCommonByte = 0, leastCommonByte = 0;

        for (int i = 0; i < 256; i++)
        {
            features.ByteFrequency[i] = (double)byteCounts[i] / bytes.Length;

            long c = byteCounts[i];
            if (c > 0) uniqueBytes++;
            if (c > maxCount) { maxCount = c; mostCommonByte = i; }
            if (c < minCount) { minCount = c; leastCommonByte = i; }
        }

        features.UniqueBytes = uniqueBytes;
        features.MostCommonByte = mostCommonByte;
        features.MostCommonByteRatio = (double)maxCount / bytes.Length;
        features.LeastCommonByte = leastCommonByte;
        features.LeastCommonByteRatio = (double)minCount / bytes.Length;
        features.ZeroByteRatio = (double)byteCounts[0] / bytes.Length;
        features.HighEntropyRatio = (double)highByteCount / bytes.Length;
        features.Entropy = ByteAnalysisHelper.ComputeEntropy(byteCounts, bytes.Length);

        features.MinBlockEntropy = blockEntropy.MinEntropy;
        features.MaxBlockEntropy = blockEntropy.MaxEntropy;
        features.MeanBlockEntropy = blockEntropy.MeanEntropy;
        features.BlockEntropyVariance = blockEntropy.Variance;
        features.MinEntropyBlockPosition = blockEntropy.MinPosition;
        features.MaxEntropyBlockPosition = blockEntropy.MaxPosition;
        features.FirstBlockEntropy = blockEntropy.FirstEntropy;
        features.LastBlockEntropy = blockEntropy.LastEntropy;

        features.PrintableCharRatio = (double)printableCount / bytes.Length;
        features.ControlCharRatio = (double)controlCount / bytes.Length;
        features.WhitespaceRatio = (double)whitespaceCount / bytes.Length;
        features.LetterRatio = (double)letterCount / bytes.Length;
        features.DigitRatio = (double)digitCount / bytes.Length;
        features.MaxZeroByteRun = maxZeroRun;

        ByteAnalysisHelper.ComputeByteMoments(byteCounts, bytes.Length,
            out double meanByteValue, out double byteValueVariance,
            out double skewness, out double kurtosis);

        ByteAnalysisHelper.ComputeByteRangeRatios(byteCounts, bytes.Length,
            out double lowByteRatio, out double printableAsciiRatio, out double extendedAsciiRatio);

        ByteAnalysisHelper.ComputeBlockEntropyStats(bytes, 4096, 128 * 1024,
            out double headBlockEntropyMin, out double headBlockEntropyMax,
            out double headBlockEntropyMean, out double headBlockEntropyVar);

        features.MeanByteValue = meanByteValue;
        features.ByteValueVariance = byteValueVariance;
        features.ByteDistributionSkewness = skewness;
        features.ByteDistributionKurtosis = kurtosis;
        features.MeanZeroRunLength = zeroRunCount > 0 ? (double)totalZeroRunLength / zeroRunCount : 0;
        features.ZeroRunCount = zeroRunCount;
        features.LowByteRatio = lowByteRatio;
        features.PrintableAsciiRatio = printableAsciiRatio;
        features.ExtendedAsciiRatio = extendedAsciiRatio;
        features.MaxNonZeroByteRun = maxNonZeroRun;
        features.MeanNonZeroRunLength = nonZeroRunCount > 0 ? (double)totalNonZeroRunLength / nonZeroRunCount : 0;

        ParsePeHeader(bytes, features);

        features.HeadBlockEntropyMin = headBlockEntropyMin;
        features.HeadBlockEntropyMax = headBlockEntropyMax;
        features.HeadBlockEntropyMean = headBlockEntropyMean;
        features.HeadBlockEntropyVar = headBlockEntropyVar;

        return features;
    }

    internal static void ParsePeHeader(ReadOnlySpan<byte> headerBytes, FileFeatures features)
    {
        features.PeNumberOfSections = 0;
        features.PeTimeDateStamp = 0;
        features.PeCharacteristics = 0;
        features.PeSizeOfHeaders = 0;
        features.PeOptionalMagic = 0;

        if (headerBytes.Length < 64) return;

        int peOffset = BitConverter.ToInt32(headerBytes.Slice(60, 4));
        if (peOffset < 0 || peOffset + 24 > headerBytes.Length || headerBytes[peOffset] != 'P' || headerBytes[peOffset + 1] != 'E')
            return;

        features.PeNumberOfSections = BitConverter.ToInt16(headerBytes.Slice(peOffset + 6, 2));
        features.PeTimeDateStamp = BitConverter.ToUInt32(headerBytes.Slice(peOffset + 8, 4));
        features.PeCharacteristics = BitConverter.ToUInt16(headerBytes.Slice(peOffset + 22, 2));

        int optHeaderOffset = peOffset + 24;
        if (optHeaderOffset + 2 > headerBytes.Length) return;

        features.PeOptionalMagic = BitConverter.ToUInt16(headerBytes.Slice(optHeaderOffset, 2));

        bool isPe32 = features.PeOptionalMagic == 0x10b;
        int sizeOfHeadersFieldOffset = isPe32 ? optHeaderOffset + 60 : optHeaderOffset + 84;

        if (sizeOfHeadersFieldOffset + 4 <= headerBytes.Length)
            features.PeSizeOfHeaders = BitConverter.ToUInt32(headerBytes.Slice(sizeOfHeadersFieldOffset, 4));
    }

    public static bool IsPeFile(byte[] bytes) => ByteAnalysisHelper.IsPeFile(bytes);
}

public class FlashFileFeatures
{
    public const int FeatureCount = FeatureSchema.FlashFeatureCount;

    public long FileSize { get; set; }
    public double Entropy { get; set; }
    public double ZeroByteRatio { get; set; }
    public double HighEntropyRatio { get; set; }
    public double PrintableCharRatio { get; set; }
    public double ControlCharRatio { get; set; }
    public double WhitespaceRatio { get; set; }
    public double LetterRatio { get; set; }
    public double DigitRatio { get; set; }
    public int UniqueBytes { get; set; }
    public double MostCommonByteRatio { get; set; }
    public int MaxZeroByteRun { get; set; }
    public double MeanByteValue { get; set; }
    public double ByteValueVariance { get; set; }
    public double ByteDistributionSkewness { get; set; }
    public double ByteDistributionKurtosis { get; set; }
    public double MeanZeroRunLength { get; set; }
    public int ZeroRunCount { get; set; }

    public float[] ByteHistogram32 { get; set; } = new float[32];

    public double LowByteRatio { get; set; }
    public double PrintableAsciiRatio { get; set; }
    public double ExtendedAsciiRatio { get; set; }
    public int MaxNonZeroByteRun { get; set; }
    public double MeanNonZeroRunLength { get; set; }

    public double HeadBlockEntropyMin { get; set; }
    public double HeadBlockEntropyMax { get; set; }
    public double HeadBlockEntropyMean { get; set; }
    public double HeadBlockEntropyVar { get; set; }
    public double TailBlockEntropyMin { get; set; }
    public double TailBlockEntropyMax { get; set; }
    public double TailBlockEntropyMean { get; set; }
    public double TailBlockEntropyVar { get; set; }

    public short PeNumberOfSections { get; set; }
    public uint PeTimeDateStamp { get; set; }
    public ushort PeCharacteristics { get; set; }
    public uint PeSizeOfHeaders { get; set; }
    public ushort PeOptionalMagic { get; set; }

    public float[] ToFloatArray()
    {
        var features = new float[FeatureCount];
        int idx = 0;

        features[idx++] = (float)Math.Log(FileSize + 1);
        features[idx++] = (float)Entropy;
        features[idx++] = (float)ZeroByteRatio;
        features[idx++] = (float)HighEntropyRatio;
        features[idx++] = (float)PrintableCharRatio;
        features[idx++] = (float)ControlCharRatio;
        features[idx++] = (float)WhitespaceRatio;
        features[idx++] = (float)LetterRatio;
        features[idx++] = (float)DigitRatio;
        features[idx++] = UniqueBytes;
        features[idx++] = (float)MostCommonByteRatio;
        features[idx++] = MaxZeroByteRun;
        features[idx++] = (float)MeanByteValue;
        features[idx++] = (float)ByteValueVariance;
        features[idx++] = (float)ByteDistributionSkewness;
        features[idx++] = (float)ByteDistributionKurtosis;
        features[idx++] = (float)MeanZeroRunLength;
        features[idx++] = ZeroRunCount;

        for (int i = 0; i < 32; i++)
            features[idx++] = ByteHistogram32[i];

        features[idx++] = (float)LowByteRatio;
        features[idx++] = MaxNonZeroByteRun;
        features[idx++] = (float)MeanNonZeroRunLength;

        features[idx++] = (float)HeadBlockEntropyMin;
        features[idx++] = (float)HeadBlockEntropyMax;
        features[idx++] = (float)HeadBlockEntropyMean;
        features[idx++] = (float)HeadBlockEntropyVar;
        features[idx++] = (float)TailBlockEntropyMin;
        features[idx++] = (float)TailBlockEntropyMax;
        features[idx++] = (float)TailBlockEntropyMean;
        features[idx++] = (float)TailBlockEntropyVar;

        features[idx++] = PeNumberOfSections;
        features[idx++] = PeTimeDateStamp;
        features[idx++] = PeCharacteristics;
        features[idx++] = PeSizeOfHeaders;
        features[idx++] = PeOptionalMagic;

        return features;
    }

    public void WriteTo(Span<float> destination)
    {
        int idx = 0;

        destination[idx++] = (float)Math.Log(FileSize + 1);
        destination[idx++] = (float)Entropy;
        destination[idx++] = (float)ZeroByteRatio;
        destination[idx++] = (float)HighEntropyRatio;
        destination[idx++] = (float)PrintableCharRatio;
        destination[idx++] = (float)ControlCharRatio;
        destination[idx++] = (float)WhitespaceRatio;
        destination[idx++] = (float)LetterRatio;
        destination[idx++] = (float)DigitRatio;
        destination[idx++] = UniqueBytes;
        destination[idx++] = (float)MostCommonByteRatio;
        destination[idx++] = MaxZeroByteRun;
        destination[idx++] = (float)MeanByteValue;
        destination[idx++] = (float)ByteValueVariance;
        destination[idx++] = (float)ByteDistributionSkewness;
        destination[idx++] = (float)ByteDistributionKurtosis;
        destination[idx++] = (float)MeanZeroRunLength;
        destination[idx++] = ZeroRunCount;

        for (int i = 0; i < 32; i++)
            destination[idx++] = ByteHistogram32[i];

        destination[idx++] = (float)LowByteRatio;
        destination[idx++] = MaxNonZeroByteRun;
        destination[idx++] = (float)MeanNonZeroRunLength;

        destination[idx++] = (float)HeadBlockEntropyMin;
        destination[idx++] = (float)HeadBlockEntropyMax;
        destination[idx++] = (float)HeadBlockEntropyMean;
        destination[idx++] = (float)HeadBlockEntropyVar;
        destination[idx++] = (float)TailBlockEntropyMin;
        destination[idx++] = (float)TailBlockEntropyMax;
        destination[idx++] = (float)TailBlockEntropyMean;
        destination[idx++] = (float)TailBlockEntropyVar;

        destination[idx++] = PeNumberOfSections;
        destination[idx++] = PeTimeDateStamp;
        destination[idx++] = PeCharacteristics;
        destination[idx++] = PeSizeOfHeaders;
        destination[idx++] = PeOptionalMagic;
    }
}

public class FlashFeatureExtractor
{
    internal const int FlashRegionSize = 512 * 1024;
    private const int PeHeaderSize = 1024;
    internal const int BlockEntropyBlockSize = 4096;
    internal const int BlockEntropyRegionSize = 128 * 1024;

    public static FlashFileFeatures ExtractFeatures(string filePath)
    {
        byte[] headBuf, tailBuf;
        int headRead, tailRead;

        using (var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.SequentialScan))
        {
            // 文件大小直接取自句柄：按路径另查一次元数据（FileInfo.Length）每次扫描都要做，在部分环境下要几十微秒。
            long fileSize = fs.Length;

            if (fileSize == 0)
                return new FlashFileFeatures { FileSize = 0 };

            if (fileSize < 64)
                throw new NotSupportedException("文件过小，无法进行PE格式验证");

            headBuf = new byte[(int)Math.Min(fileSize, FlashRegionSize)];
            headRead = fs.Read(headBuf, 0, headBuf.Length);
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
            if (fileSize <= FlashRegionSize)
                return ExtractFromRegions(headBuf, headBuf, fileSize);

            // 尾部窗口只有开头 BlockEntropyRegionSize 字节参与块熵统计，大文件不必读满整个区域。
            tailBuf = new byte[BlockEntropyRegionSize];
            long tailPos = fileSize - FlashRegionSize;
            fs.Position = tailPos;
            tailRead = fs.Read(tailBuf, 0, tailBuf.Length);
            while (tailRead < tailBuf.Length)
            {
                int read = fs.Read(tailBuf, tailRead, tailBuf.Length - tailRead);
                if (read == 0) break;
                tailRead += read;
            }
            if (tailRead < tailBuf.Length) Array.Resize(ref tailBuf, tailRead);

            return ExtractFromRegions(headBuf, tailBuf, fileSize);
        }
    }

    public static async Task<FlashFileFeatures> ExtractFeaturesAsync(string filePath)
    {
        byte[] headBuf, tailBuf;
        int headRead, tailRead;

        using (var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.SequentialScan))
        {
            // 文件大小直接取自句柄：按路径另查一次元数据（FileInfo.Length）每次扫描都要做，在部分环境下要几十微秒。
            long fileSize = fs.Length;

            if (fileSize == 0)
                return new FlashFileFeatures { FileSize = 0 };

            if (fileSize < 64)
                throw new NotSupportedException("文件过小，无法进行PE格式验证");

            headBuf = new byte[(int)Math.Min(fileSize, FlashRegionSize)];
            headRead = await fs.ReadAsync(headBuf, 0, headBuf.Length);
            if (headRead < 64 || !ByteAnalysisHelper.IsPeFileHeader(headBuf.AsSpan(0, headRead)))
                throw new NotSupportedException("不支持该文件类型");

            while (headRead < headBuf.Length)
            {
                int read = await fs.ReadAsync(headBuf, headRead, headBuf.Length - headRead);
                if (read == 0) break;
                headRead += read;
            }
            if (headRead < headBuf.Length) Array.Resize(ref headBuf, headRead);

            // 文件不超过一个区域时尾部窗口就是整个文件：直接复用头缓冲，与 ExtractFromBytes 的传参一致。
            if (fileSize <= FlashRegionSize)
                return ExtractFromRegions(headBuf, headBuf, fileSize);

            // 尾部窗口只有开头 BlockEntropyRegionSize 字节参与块熵统计，大文件不必读满整个区域。
            tailBuf = new byte[BlockEntropyRegionSize];
            long tailPos = fileSize - FlashRegionSize;
            fs.Position = tailPos;
            tailRead = await fs.ReadAsync(tailBuf, 0, tailBuf.Length);
            while (tailRead < tailBuf.Length)
            {
                int read = await fs.ReadAsync(tailBuf, tailRead, tailBuf.Length - tailRead);
                if (read == 0) break;
                tailRead += read;
            }
            if (tailRead < tailBuf.Length) Array.Resize(ref tailBuf, tailRead);

            return ExtractFromRegions(headBuf, tailBuf, fileSize);
        }
    }

    public static FlashFileFeatures ExtractFromBytes(byte[] bytes)
    {
        if (bytes.Length < 64 || !ByteAnalysisHelper.IsPeFile(bytes))
            throw new NotSupportedException("不支持该文件类型");

        if (bytes.Length <= FlashRegionSize)
            return ExtractFromRegions(bytes, bytes, bytes.Length);

        var headBuf = new byte[FlashRegionSize];
        Array.Copy(bytes, headBuf, FlashRegionSize);

        int tailStart = bytes.Length - FlashRegionSize;
        var tailBuf = new byte[FlashRegionSize];
        Array.Copy(bytes, tailStart, tailBuf, 0, FlashRegionSize);

        return ExtractFromRegions(headBuf, tailBuf, bytes.Length);
    }

    internal static FlashFileFeatures ExtractFromRegions(byte[] headBytes, byte[] tailBytes, long actualFileSize)
    {
        var features = new FlashFileFeatures { FileSize = actualFileSize };

        if (headBytes.Length == 0)
            return features;

        Span<long> byteCounts = stackalloc long[256];

        ByteAnalysisHelper.ComputeCommonStatsSpan(headBytes, byteCounts,
            out int printableCount, out int controlCount, out int whitespaceCount,
            out int letterCount, out int digitCount, out int maxZeroRun, out int highByteCount,
            out int zeroRunCount, out long totalZeroRunLength,
            out int maxNonZeroRun, out long totalNonZeroRunLength, out int nonZeroRunCount);

        ByteAnalysisHelper.ComputeStatsSummary(byteCounts, headBytes.Length,
            out int uniqueBytes, out double mostCommonByteRatio, out double zeroByteRatio);

        ByteAnalysisHelper.ComputeByteMoments(byteCounts, headBytes.Length,
            out double meanByteValue, out double byteValueVariance,
            out double skewness, out double kurtosis);

        ByteAnalysisHelper.ComputeByteHistogram32(byteCounts, headBytes.Length, features.ByteHistogram32);
        ByteAnalysisHelper.ComputeByteRangeRatios(byteCounts, headBytes.Length,
            out double lowByteRatio, out double printableAsciiRatio, out double extendedAsciiRatio);

        features.UniqueBytes = uniqueBytes;
        features.MostCommonByteRatio = mostCommonByteRatio;
        features.ZeroByteRatio = zeroByteRatio;
        features.HighEntropyRatio = (double)highByteCount / headBytes.Length;
        features.Entropy = ByteAnalysisHelper.ComputeEntropy(byteCounts, headBytes.Length);
        features.PrintableCharRatio = (double)printableCount / headBytes.Length;
        features.ControlCharRatio = (double)controlCount / headBytes.Length;
        features.WhitespaceRatio = (double)whitespaceCount / headBytes.Length;
        features.LetterRatio = (double)letterCount / headBytes.Length;
        features.DigitRatio = (double)digitCount / headBytes.Length;
        features.MaxZeroByteRun = maxZeroRun;
        features.MeanByteValue = meanByteValue;
        features.ByteValueVariance = byteValueVariance;
        features.ByteDistributionSkewness = skewness;
        features.ByteDistributionKurtosis = kurtosis;
        features.MeanZeroRunLength = zeroRunCount > 0 ? (double)totalZeroRunLength / zeroRunCount : 0;
        features.ZeroRunCount = zeroRunCount;

        features.LowByteRatio = lowByteRatio;
        features.PrintableAsciiRatio = printableAsciiRatio;
        features.ExtendedAsciiRatio = extendedAsciiRatio;
        features.MaxNonZeroByteRun = maxNonZeroRun;
        features.MeanNonZeroRunLength = nonZeroRunCount > 0 ? (double)totalNonZeroRunLength / nonZeroRunCount : 0;

        ByteAnalysisHelper.ComputeBlockEntropyStats(headBytes, BlockEntropyBlockSize, BlockEntropyRegionSize,
            out double hMin, out double hMax, out double hMean, out double hVar);
        features.HeadBlockEntropyMin = hMin;
        features.HeadBlockEntropyMax = hMax;
        features.HeadBlockEntropyMean = hMean;
        features.HeadBlockEntropyVar = hVar;

        if (tailBytes.Length > 0 && !ReferenceEquals(tailBytes, headBytes))
        {
            ByteAnalysisHelper.ComputeBlockEntropyStats(tailBytes, BlockEntropyBlockSize, BlockEntropyRegionSize,
                out double tMin, out double tMax, out double tMean, out double tVar);
            features.TailBlockEntropyMin = tMin;
            features.TailBlockEntropyMax = tMax;
            features.TailBlockEntropyMean = tMean;
            features.TailBlockEntropyVar = tVar;
        }
        else
        {
            features.TailBlockEntropyMin = hMin;
            features.TailBlockEntropyMax = hMax;
            features.TailBlockEntropyMean = hMean;
            features.TailBlockEntropyVar = hVar;
        }

        ParsePeHeader(headBytes, features);

        return features;
    }

    internal static void ParsePeHeader(ReadOnlySpan<byte> headerBytes, FlashFileFeatures features)
    {
        features.PeNumberOfSections = 0;
        features.PeTimeDateStamp = 0;
        features.PeCharacteristics = 0;
        features.PeSizeOfHeaders = 0;
        features.PeOptionalMagic = 0;

        if (headerBytes.Length < 64) return;

        int peOffset = BitConverter.ToInt32(headerBytes.Slice(60, 4));
        if (peOffset < 0 || peOffset + 24 > headerBytes.Length || headerBytes[peOffset] != 'P' || headerBytes[peOffset + 1] != 'E')
            return;

        features.PeNumberOfSections = BitConverter.ToInt16(headerBytes.Slice(peOffset + 6, 2));
        features.PeTimeDateStamp = BitConverter.ToUInt32(headerBytes.Slice(peOffset + 8, 4));
        features.PeCharacteristics = BitConverter.ToUInt16(headerBytes.Slice(peOffset + 22, 2));

        int optHeaderOffset = peOffset + 24;
        if (optHeaderOffset + 2 > headerBytes.Length) return;

        features.PeOptionalMagic = BitConverter.ToUInt16(headerBytes.Slice(optHeaderOffset, 2));

        bool isPe32 = features.PeOptionalMagic == 0x10b;
        int sizeOfHeadersFieldOffset = isPe32 ? optHeaderOffset + 60 : optHeaderOffset + 84;

        if (sizeOfHeadersFieldOffset + 4 <= headerBytes.Length)
            features.PeSizeOfHeaders = BitConverter.ToUInt32(headerBytes.Slice(sizeOfHeadersFieldOffset, 4));
    }

    public static bool IsPeFile(byte[] bytes) => ByteAnalysisHelper.IsPeFile(bytes);

    public static bool IsPeFileFromPath(string filePath)
    {
        try
        {
            var fileInfo = new FileInfo(filePath);
            if (fileInfo.Length < 64)
                return false;

            byte[] header = new byte[PeHeaderSize];
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, PeHeaderSize, FileOptions.SequentialScan);
            int read = fs.Read(header, 0, Math.Min((int)fileInfo.Length, PeHeaderSize));
            if (read < 64)
                return false;

            return ByteAnalysisHelper.IsPeFileHeader(header.AsSpan(0, read));
        }
        catch
        {
            return false;
        }
    }
}

public class FileFeatures
{
    public const int FeatureCount = FeatureSchema.StandardFeatureCount;

    public double[] ByteFrequency { get; set; } = new double[256];
    public long FileSize { get; set; }
    public double Entropy { get; set; }
    public double MinBlockEntropy { get; set; }
    public double MaxBlockEntropy { get; set; }
    public double MeanBlockEntropy { get; set; }
    public double BlockEntropyVariance { get; set; }
    public double MinEntropyBlockPosition { get; set; }
    public double MaxEntropyBlockPosition { get; set; }
    public double FirstBlockEntropy { get; set; }
    public double LastBlockEntropy { get; set; }
    public int UniqueBytes { get; set; }
    public int MostCommonByte { get; set; }
    public double MostCommonByteRatio { get; set; }
    public int LeastCommonByte { get; set; }
    public double LeastCommonByteRatio { get; set; }
    public double PrintableCharRatio { get; set; }
    public double ControlCharRatio { get; set; }
    public double WhitespaceRatio { get; set; }
    public double LetterRatio { get; set; }
    public double DigitRatio { get; set; }
    public int MaxZeroByteRun { get; set; }

    public double ZeroByteRatio { get; set; }
    public double HighEntropyRatio { get; set; }

    public double MeanByteValue { get; set; }
    public double ByteValueVariance { get; set; }
    public double ByteDistributionSkewness { get; set; }
    public double ByteDistributionKurtosis { get; set; }
    public double MeanZeroRunLength { get; set; }
    public int ZeroRunCount { get; set; }
    public double LowByteRatio { get; set; }
    public double PrintableAsciiRatio { get; set; }
    public double ExtendedAsciiRatio { get; set; }
    public int MaxNonZeroByteRun { get; set; }
    public double MeanNonZeroRunLength { get; set; }
    public short PeNumberOfSections { get; set; }
    public uint PeTimeDateStamp { get; set; }
    public ushort PeCharacteristics { get; set; }
    public uint PeSizeOfHeaders { get; set; }
    public ushort PeOptionalMagic { get; set; }
    public double HeadBlockEntropyMin { get; set; }
    public double HeadBlockEntropyMax { get; set; }
    public double HeadBlockEntropyMean { get; set; }
    public double HeadBlockEntropyVar { get; set; }

    public float[] ToFloatArray()
    {
        var features = new float[FeatureCount];
        int idx = 0;

        for (int i = 0; i < 256; i++)
            features[idx++] = (float)ByteFrequency[i];

        features[idx++] = (float)Math.Log(FileSize + 1);
        features[idx++] = (float)Entropy;
        features[idx++] = (float)MinBlockEntropy;
        features[idx++] = (float)MaxBlockEntropy;
        features[idx++] = (float)MeanBlockEntropy;
        features[idx++] = (float)BlockEntropyVariance;
        features[idx++] = (float)MinEntropyBlockPosition;
        features[idx++] = (float)MaxEntropyBlockPosition;
        features[idx++] = (float)FirstBlockEntropy;
        features[idx++] = (float)LastBlockEntropy;
        features[idx++] = UniqueBytes;
        features[idx++] = MostCommonByte;
        features[idx++] = (float)MostCommonByteRatio;
        features[idx++] = LeastCommonByte;
        features[idx++] = (float)LeastCommonByteRatio;
        features[idx++] = (float)PrintableCharRatio;
        features[idx++] = (float)ControlCharRatio;
        features[idx++] = (float)WhitespaceRatio;
        features[idx++] = (float)LetterRatio;
        features[idx++] = (float)DigitRatio;
        features[idx++] = MaxZeroByteRun;
        features[idx++] = (float)ZeroByteRatio;
        features[idx++] = (float)HighEntropyRatio;
        features[idx++] = (float)MeanByteValue;
        features[idx++] = (float)ByteValueVariance;
        features[idx++] = (float)ByteDistributionSkewness;
        features[idx++] = (float)ByteDistributionKurtosis;
        features[idx++] = (float)MeanZeroRunLength;
        features[idx++] = ZeroRunCount;
        features[idx++] = (float)LowByteRatio;
        features[idx++] = MaxNonZeroByteRun;
        features[idx++] = (float)MeanNonZeroRunLength;
        features[idx++] = PeNumberOfSections;
        features[idx++] = PeTimeDateStamp;
        features[idx++] = PeCharacteristics;
        features[idx++] = PeSizeOfHeaders;
        features[idx++] = PeOptionalMagic;
        features[idx++] = (float)HeadBlockEntropyMin;
        features[idx++] = (float)HeadBlockEntropyMax;
        features[idx++] = (float)HeadBlockEntropyMean;
        features[idx++] = (float)HeadBlockEntropyVar;

        return features;
    }

    public void WriteTo(Span<float> destination)
    {
        int idx = 0;

        for (int i = 0; i < 256; i++)
            destination[idx++] = (float)ByteFrequency[i];

        destination[idx++] = (float)Math.Log(FileSize + 1);
        destination[idx++] = (float)Entropy;
        destination[idx++] = (float)MinBlockEntropy;
        destination[idx++] = (float)MaxBlockEntropy;
        destination[idx++] = (float)MeanBlockEntropy;
        destination[idx++] = (float)BlockEntropyVariance;
        destination[idx++] = (float)MinEntropyBlockPosition;
        destination[idx++] = (float)MaxEntropyBlockPosition;
        destination[idx++] = (float)FirstBlockEntropy;
        destination[idx++] = (float)LastBlockEntropy;
        destination[idx++] = UniqueBytes;
        destination[idx++] = MostCommonByte;
        destination[idx++] = (float)MostCommonByteRatio;
        destination[idx++] = LeastCommonByte;
        destination[idx++] = (float)LeastCommonByteRatio;
        destination[idx++] = (float)PrintableCharRatio;
        destination[idx++] = (float)ControlCharRatio;
        destination[idx++] = (float)WhitespaceRatio;
        destination[idx++] = (float)LetterRatio;
        destination[idx++] = (float)DigitRatio;
        destination[idx++] = MaxZeroByteRun;
        destination[idx++] = (float)ZeroByteRatio;
        destination[idx++] = (float)HighEntropyRatio;
        destination[idx++] = (float)MeanByteValue;
        destination[idx++] = (float)ByteValueVariance;
        destination[idx++] = (float)ByteDistributionSkewness;
        destination[idx++] = (float)ByteDistributionKurtosis;
        destination[idx++] = (float)MeanZeroRunLength;
        destination[idx++] = ZeroRunCount;
        destination[idx++] = (float)LowByteRatio;
        destination[idx++] = MaxNonZeroByteRun;
        destination[idx++] = (float)MeanNonZeroRunLength;
        destination[idx++] = PeNumberOfSections;
        destination[idx++] = PeTimeDateStamp;
        destination[idx++] = PeCharacteristics;
        destination[idx++] = PeSizeOfHeaders;
        destination[idx++] = PeOptionalMagic;
        destination[idx++] = (float)HeadBlockEntropyMin;
        destination[idx++] = (float)HeadBlockEntropyMax;
        destination[idx++] = (float)HeadBlockEntropyMean;
        destination[idx++] = (float)HeadBlockEntropyVar;
    }
}

public class ProRawStatFeatures
{
    public const int FeaturesPerSection = 40;
    public const int SectionCount = 3;
    public const int TotalCount = FeatureSchema.ProRawStatCount;
    public const int SectionSize = 512;

    public float[] Features { get; } = new float[TotalCount];

    public float[] ToFloatArray()
    {
        var result = new float[TotalCount];
        Array.Copy(Features, result, TotalCount);
        return result;
    }

    public void WriteTo(Span<float> destination)
    {
        Features.AsSpan().CopyTo(destination);
    }
}

public static class ProRawStatExtractor
{
    public static ProRawStatFeatures ExtractFromBytes(byte[] bytes)
    {
        var result = new ProRawStatFeatures();
        int fileSize = bytes.Length;
        int sectionSize = ProRawStatFeatures.SectionSize;

        int headLength = Math.Min(sectionSize, fileSize);
        ExtractSectionStats(bytes, 0, headLength, fileSize, result.Features, 0);

        int midStart = Math.Max(0, fileSize / 2 - sectionSize / 2);
        int midLength = Math.Min(sectionSize, fileSize - midStart);
        ExtractSectionStats(bytes, midStart, midLength, fileSize, result.Features, ProRawStatFeatures.FeaturesPerSection);

        int tailStart = Math.Max(0, fileSize - sectionSize);
        int tailLength = fileSize - tailStart;
        ExtractSectionStats(bytes, tailStart, tailLength, fileSize, result.Features, ProRawStatFeatures.FeaturesPerSection * 2);

        return result;
    }

    private static void ExtractSectionStats(byte[] bytes, int start, int length, int fileSize, float[] destination, int offset)
    {
        if (length <= 0 || start >= bytes.Length)
            return;

        int actualLength = Math.Min(length, bytes.Length - start);
        if (actualLength <= 0)
            return;

        Span<long> byteCounts = stackalloc long[256];
        byteCounts.Clear();

        int printableCount = 0;
        int letterCount = 0;
        int digitCount = 0;
        int highByteCount = 0;
        int zeroCount = 0;
        int maxZeroRun = 0;
        int currentZeroRun = 0;

        for (int i = 0; i < actualLength; i++)
        {
            byte b = bytes[start + i];
            byteCounts[b]++;

            if (b == 0)
            {
                zeroCount++;
                currentZeroRun++;
                if (currentZeroRun > maxZeroRun)
                    maxZeroRun = currentZeroRun;
            }
            else
            {
                currentZeroRun = 0;
            }

            if (b >= 0x80)
                highByteCount++;

            if (b is >= 32 and <= 126)
            {
                printableCount++;
                if (b is >= 65 and <= 90 or >= 97 and <= 122)
                    letterCount++;
                else if (b is >= 48 and <= 57)
                    digitCount++;
            }
        }

        double entropy = 0;
        for (int i = 0; i < 256; i++)
        {
            if (byteCounts[i] > 0)
            {
                double p = (double)byteCounts[i] / actualLength;
                entropy -= p * Math.Log2(p);
            }
        }
        destination[offset + 0] = (float)entropy;

        for (int bin = 0; bin < 32; bin++)
        {
            long sum = 0;
            for (int j = 0; j < 8; j++)
                sum += byteCounts[bin * 8 + j];
            destination[offset + 1 + bin] = actualLength > 0 ? (float)sum / actualLength : 0f;
        }

        destination[offset + 33] = actualLength > 0 ? (float)printableCount / actualLength : 0f;
        destination[offset + 34] = actualLength > 0 ? (float)zeroCount / actualLength : 0f;
        destination[offset + 35] = actualLength > 0 ? (float)highByteCount / actualLength : 0f;
        destination[offset + 36] = actualLength > 0 ? (float)letterCount / actualLength : 0f;
        destination[offset + 37] = actualLength > 0 ? (float)digitCount / actualLength : 0f;
        destination[offset + 38] = actualLength > 0 ? (float)maxZeroRun / actualLength : 0f;
        destination[offset + 39] = fileSize > 0 ? (float)actualLength / fileSize : 0f;
    }
}

public class ProHybridFileFeatures
{
    public const int StructuralFeatureCount = FeatureSchema.ProStructuralCount;
    public const int RawStatFeatureCount = ProRawStatFeatures.TotalCount;
    public const int FixedFeatureCount = FileFeatures.FeatureCount + FlashFileFeatures.FeatureCount + StructuralFeatureCount;
    public static int FeatureCount => FeatureSchema.ProHybridFeatureCount;

    public int FeatureLength { get; }
    public float[] Features { get; }

    public ProHybridFileFeatures()
    {
        FeatureLength = FeatureCount;
        Features = new float[FeatureLength];
    }

    public static bool IsProFeatureCount(int featureCount)
    {
        return featureCount == FeatureCount;
    }

    public float[] ToFloatArray()
    {
        var result = new float[FeatureLength];
        Array.Copy(Features, result, FeatureLength);
        return result;
    }
}

public static class ProHybridFeatureExtractor
{
    public static ProHybridFileFeatures ExtractFeatures(string filePath)
    {
        var bytes = File.ReadAllBytes(filePath);
        return ExtractFromBytes(bytes);
    }

    public static ProHybridFileFeatures ExtractFromBytes(byte[] bytes)
    {
        if (bytes.Length == 0)
            throw new NotSupportedException("文件为空");

        if (bytes.Length < 64 || !ByteAnalysisHelper.IsPeFile(bytes))
            throw new NotSupportedException("不支持该文件类型");

        var result = new ProHybridFileFeatures();
        var span = result.Features.AsSpan();
        int idx = 0;

        ComputeUnifiedStats(bytes,
            out RegionStats fullStats,
            out RegionStats headStats, out int headLen, out int tailStart,
            out RegionStats rawHeadStats,
            out RegionStats rawMidStats,
            out RegionStats rawTailStats,
            out BlockEntropyResult blockEntropy);

        // Standard 与 Flash 的 head 块熵都是文件前 128KB，只算一次两边共用。
        ByteAnalysisHelper.ComputeBlockEntropyStats(bytes, 4096, 128 * 1024,
            out double headBlockEntropyMin, out double headBlockEntropyMax,
            out double headBlockEntropyMean, out double headBlockEntropyVar);

        BuildStandardFeatures(bytes, fullStats, blockEntropy,
            headBlockEntropyMin, headBlockEntropyMax, headBlockEntropyMean, headBlockEntropyVar)
            .WriteTo(span.Slice(idx, FileFeatures.FeatureCount));
        idx += FileFeatures.FeatureCount;

        // 头尾窗口直接引用整文件的切片，块熵只取各自前 128KB，不再拷贝 512KB 的 head/tail。
        ReadOnlySpan<byte> headWindow = bytes.AsSpan(0, headLen);
        double tailBlockEntropyMin = headBlockEntropyMin;
        double tailBlockEntropyMax = headBlockEntropyMax;
        double tailBlockEntropyMean = headBlockEntropyMean;
        double tailBlockEntropyVar = headBlockEntropyVar;
        if (bytes.Length > FlashFeatureExtractor.FlashRegionSize)
        {
            ReadOnlySpan<byte> tailWindow = bytes.AsSpan(tailStart, FlashFeatureExtractor.FlashRegionSize);
            ByteAnalysisHelper.ComputeBlockEntropyStats(tailWindow, FlashFeatureExtractor.BlockEntropyBlockSize, FlashFeatureExtractor.BlockEntropyRegionSize,
                out tailBlockEntropyMin, out tailBlockEntropyMax, out tailBlockEntropyMean, out tailBlockEntropyVar);
        }

        BuildFlashFeatures(headWindow, headStats, bytes.Length,
            headBlockEntropyMin, headBlockEntropyMax, headBlockEntropyMean, headBlockEntropyVar,
            tailBlockEntropyMin, tailBlockEntropyMax, tailBlockEntropyMean, tailBlockEntropyVar)
            .WriteTo(span.Slice(idx, FlashFileFeatures.FeatureCount));
        idx += FlashFileFeatures.FeatureCount;

        BuildProRawStatFeatures(rawHeadStats, rawMidStats, rawTailStats, bytes.Length).WriteTo(span.Slice(idx, ProRawStatFeatures.TotalCount));
        idx += ProRawStatFeatures.TotalCount;

        ExtractStructuralFeatures(bytes).AsSpan().CopyTo(span.Slice(idx, ProHybridFileFeatures.StructuralFeatureCount));
        idx += ProHybridFileFeatures.StructuralFeatureCount;

        ImportFeatureExtractor.ExtractFromBytes(bytes).WriteTo(span.Slice(idx, FeatureSchema.ProImportBehaviorCount));

        return result;
    }

    private sealed class RegionStats
    {
        private readonly long[] _counts;
        private readonly int _offset;

        public RegionStats(long[] counts, int offset)
        {
            _counts = counts;
            _offset = offset;
        }

        public Span<long> Counts => _counts.AsSpan(_offset, 256);

        public int PrintableCount { get; set; }
        public int ControlCount { get; set; }
        public int WhitespaceCount { get; set; }
        public int LetterCount { get; set; }
        public int DigitCount { get; set; }
        public int MaxZeroRun { get; set; }
        public int HighByteCount { get; set; }
        public int ZeroRunCount { get; set; }
        public long TotalZeroRunLength { get; set; }
        public int MaxNonZeroRun { get; set; }
        public long TotalNonZeroRunLength { get; set; }
        public int NonZeroRunCount { get; set; }
    }

    private static void UpdateRegion(RegionStats stats, byte b, byte cls, ref int zeroRun, ref int nonZeroRun)
    {
        stats.Counts[b]++;

        stats.HighByteCount += cls & 1;
        stats.WhitespaceCount += (cls >> 1) & 1;
        int printable = (cls >> 2) & 1;
        stats.PrintableCount += printable;
        stats.ControlCount += printable ^ 1;
        stats.LetterCount += (cls >> 3) & printable;
        stats.DigitCount += (cls >> 4) & printable;

        if (b == 0)
        {
            if (nonZeroRun > 0)
            {
                stats.NonZeroRunCount++;
                stats.TotalNonZeroRunLength += nonZeroRun;
                if (nonZeroRun > stats.MaxNonZeroRun)
                    stats.MaxNonZeroRun = nonZeroRun;
                nonZeroRun = 0;
            }
            zeroRun++;
            if (zeroRun > stats.MaxZeroRun)
                stats.MaxZeroRun = zeroRun;
        }
        else
        {
            if (zeroRun > 0)
            {
                stats.ZeroRunCount++;
                stats.TotalZeroRunLength += zeroRun;
                zeroRun = 0;
            }
            nonZeroRun++;
        }
    }

    private static void FinalizeRegion(RegionStats stats, int zeroRun, int nonZeroRun)
    {
        if (zeroRun > 0)
        {
            stats.ZeroRunCount++;
            stats.TotalZeroRunLength += zeroRun;
        }
        if (nonZeroRun > 0)
        {
            stats.NonZeroRunCount++;
            stats.TotalNonZeroRunLength += nonZeroRun;
            if (nonZeroRun > stats.MaxNonZeroRun)
                stats.MaxNonZeroRun = nonZeroRun;
        }
    }

    private static void ComputeUnifiedStats(byte[] bytes,
        out RegionStats fullStats,
        out RegionStats headStats, out int headLen, out int tailStart,
        out RegionStats rawHeadStats,
        out RegionStats rawMidStats,
        out RegionStats rawTailStats,
        out BlockEntropyResult blockEntropy)
    {
        int len = bytes.Length;
        headLen = Math.Min(len, FlashFeatureExtractor.FlashRegionSize);
        tailStart = Math.Max(0, len - FlashFeatureExtractor.FlashRegionSize);

        int rawHeadLen = Math.Min(len, ProRawStatFeatures.SectionSize);
        int rawMidStart = Math.Max(0, len / 2 - ProRawStatFeatures.SectionSize / 2);
        int rawMidEnd = Math.Min(len, rawMidStart + ProRawStatFeatures.SectionSize);
        int rawTailStart = Math.Max(0, len - ProRawStatFeatures.SectionSize);

        var counts = new long[5 * 256];

        fullStats = new RegionStats(counts, 0);
        headStats = new RegionStats(counts, 256);
        rawHeadStats = new RegionStats(counts, 512);
        rawMidStats = new RegionStats(counts, 768);
        rawTailStats = new RegionStats(counts, 1024);

        ReadOnlySpan<byte> clsSpan = ByteAnalysisHelper.ByteClass;

        int fullZeroRun = 0, fullNonZeroRun = 0;
        int headZeroRun = 0, headNonZeroRun = 0;
        int rawHeadZeroRun = 0, rawHeadNonZeroRun = 0;
        int rawMidZeroRun = 0, rawMidNonZeroRun = 0;
        int rawTailZeroRun = 0, rawTailNonZeroRun = 0;

        const int blockSize = 256;
        int numBlocks = (len + blockSize - 1) / blockSize;
        if (numBlocks == 0)
        {
            blockEntropy = new BlockEntropyResult(0, 0, 0, 0, 0, 0, 0, 0);
        }
        else
        {
            Span<long> blockByteCounts = stackalloc long[256];
            double minEntropy = double.MaxValue;
            double maxEntropy = double.MinValue;
            double totalEntropy = 0;
            double totalEntropySquared = 0;
            int minEntropyBlockIdx = 0;
            int maxEntropyBlockIdx = 0;
            double firstBlockEntropy = 0;
            double lastBlockEntropy = 0;
            int blockIdx = 0;
            int blockStart = 0;

            Span<int> points = stackalloc int[7];
            points[0] = 0;
            points[1] = rawHeadLen;
            points[2] = headLen;
            points[3] = rawMidStart;
            points[4] = rawMidEnd;
            points[5] = rawTailStart;
            points[6] = len;
            points.Sort();

            for (int seg = 0; seg < points.Length - 1; seg++)
            {
                int segStart = points[seg];
                int segEnd = points[seg + 1];
                if (segStart >= segEnd)
                    continue;

                bool inHead = segStart < headLen && segEnd > 0;
                bool inRawHead = segStart < rawHeadLen && segEnd > 0;
                bool inRawMid = segStart < rawMidEnd && segEnd > rawMidStart;
                bool inRawTail = segStart < len && segEnd > rawTailStart;

                for (int i = segStart; i < segEnd; i++)
                {
                    byte b = bytes[i];
                    byte cls = clsSpan[b];

                    UpdateRegion(fullStats, b, cls, ref fullZeroRun, ref fullNonZeroRun);

                    if (inHead)
                        UpdateRegion(headStats, b, cls, ref headZeroRun, ref headNonZeroRun);
                    if (inRawHead)
                        UpdateRegion(rawHeadStats, b, cls, ref rawHeadZeroRun, ref rawHeadNonZeroRun);
                    if (inRawMid)
                        UpdateRegion(rawMidStats, b, cls, ref rawMidZeroRun, ref rawMidNonZeroRun);
                    if (inRawTail)
                        UpdateRegion(rawTailStats, b, cls, ref rawTailZeroRun, ref rawTailNonZeroRun);

                    blockByteCounts[b]++;
                    if ((i + 1) % blockSize == 0 || i == len - 1)
                    {
                        int currentBlockSize = i - blockStart + 1;
                        double blockEntropyValue = ByteAnalysisHelper.ComputeBlockEntropy(blockByteCounts, blockSize, currentBlockSize);

                        if (blockIdx == 0) firstBlockEntropy = blockEntropyValue;
                        if (blockIdx == numBlocks - 1) lastBlockEntropy = blockEntropyValue;
                        if (blockEntropyValue < minEntropy)
                        {
                            minEntropy = blockEntropyValue;
                            minEntropyBlockIdx = blockIdx;
                        }
                        if (blockEntropyValue > maxEntropy)
                        {
                            maxEntropy = blockEntropyValue;
                            maxEntropyBlockIdx = blockIdx;
                        }
                        totalEntropy += blockEntropyValue;
                        totalEntropySquared += blockEntropyValue * blockEntropyValue;

                        blockIdx++;
                        blockStart = i + 1;
                        blockByteCounts.Clear();
                    }
                }
            }

            double meanEntropy = totalEntropy / numBlocks;
            double variance = (totalEntropySquared / numBlocks) - (meanEntropy * meanEntropy);
            if (variance < 0) variance = 0;

            blockEntropy = new BlockEntropyResult(
                minEntropy,
                maxEntropy,
                meanEntropy,
                variance,
                numBlocks > 1 ? (double)minEntropyBlockIdx / (numBlocks - 1) : 0,
                numBlocks > 1 ? (double)maxEntropyBlockIdx / (numBlocks - 1) : 0,
                firstBlockEntropy,
                lastBlockEntropy);
        }

        FinalizeRegion(fullStats, fullZeroRun, fullNonZeroRun);
        FinalizeRegion(headStats, headZeroRun, headNonZeroRun);
        FinalizeRegion(rawHeadStats, rawHeadZeroRun, rawHeadNonZeroRun);
        FinalizeRegion(rawMidStats, rawMidZeroRun, rawMidNonZeroRun);
        FinalizeRegion(rawTailStats, rawTailZeroRun, rawTailNonZeroRun);
    }

    private static FileFeatures BuildStandardFeatures(byte[] bytes, RegionStats stats, BlockEntropyResult blockEntropy,
        double headBlockEntropyMin, double headBlockEntropyMax, double headBlockEntropyMean, double headBlockEntropyVar)
    {
        var features = new FileFeatures { FileSize = bytes.Length };
        if (bytes.Length == 0)
            return features;

        int length = bytes.Length;
        Span<long> byteCounts = stackalloc long[256];
        stats.Counts.CopyTo(byteCounts);

        int uniqueBytes = 0;
        long maxCount = 0, minCount = long.MaxValue;
        int mostCommonByte = 0, leastCommonByte = 0;

        for (int i = 0; i < 256; i++)
        {
            features.ByteFrequency[i] = (double)byteCounts[i] / length;

            long c = byteCounts[i];
            if (c > 0) uniqueBytes++;
            if (c > maxCount) { maxCount = c; mostCommonByte = i; }
            if (c < minCount) { minCount = c; leastCommonByte = i; }
        }

        features.UniqueBytes = uniqueBytes;
        features.MostCommonByte = mostCommonByte;
        features.MostCommonByteRatio = (double)maxCount / length;
        features.LeastCommonByte = leastCommonByte;
        features.LeastCommonByteRatio = (double)minCount / length;
        features.ZeroByteRatio = (double)byteCounts[0] / length;
        features.HighEntropyRatio = (double)stats.HighByteCount / length;
        features.Entropy = ByteAnalysisHelper.ComputeEntropy(byteCounts, length);

        features.MinBlockEntropy = blockEntropy.MinEntropy;
        features.MaxBlockEntropy = blockEntropy.MaxEntropy;
        features.MeanBlockEntropy = blockEntropy.MeanEntropy;
        features.BlockEntropyVariance = blockEntropy.Variance;
        features.MinEntropyBlockPosition = blockEntropy.MinPosition;
        features.MaxEntropyBlockPosition = blockEntropy.MaxPosition;
        features.FirstBlockEntropy = blockEntropy.FirstEntropy;
        features.LastBlockEntropy = blockEntropy.LastEntropy;

        features.PrintableCharRatio = (double)stats.PrintableCount / length;
        features.ControlCharRatio = (double)stats.ControlCount / length;
        features.WhitespaceRatio = (double)stats.WhitespaceCount / length;
        features.LetterRatio = (double)stats.LetterCount / length;
        features.DigitRatio = (double)stats.DigitCount / length;
        features.MaxZeroByteRun = stats.MaxZeroRun;

        ByteAnalysisHelper.ComputeByteMoments(byteCounts, length,
            out double meanByteValue, out double byteValueVariance,
            out double skewness, out double kurtosis);

        ByteAnalysisHelper.ComputeByteRangeRatios(byteCounts, length,
            out double lowByteRatio, out double printableAsciiRatio, out double extendedAsciiRatio);

        features.MeanByteValue = meanByteValue;
        features.ByteValueVariance = byteValueVariance;
        features.ByteDistributionSkewness = skewness;
        features.ByteDistributionKurtosis = kurtosis;
        features.MeanZeroRunLength = stats.ZeroRunCount > 0 ? (double)stats.TotalZeroRunLength / stats.ZeroRunCount : 0;
        features.ZeroRunCount = stats.ZeroRunCount;
        features.LowByteRatio = lowByteRatio;
        features.PrintableAsciiRatio = printableAsciiRatio;
        features.ExtendedAsciiRatio = extendedAsciiRatio;
        features.MaxNonZeroByteRun = stats.MaxNonZeroRun;
        features.MeanNonZeroRunLength = stats.NonZeroRunCount > 0 ? (double)stats.TotalNonZeroRunLength / stats.NonZeroRunCount : 0;

        FeatureExtractor.ParsePeHeader(bytes, features);

        features.HeadBlockEntropyMin = headBlockEntropyMin;
        features.HeadBlockEntropyMax = headBlockEntropyMax;
        features.HeadBlockEntropyMean = headBlockEntropyMean;
        features.HeadBlockEntropyVar = headBlockEntropyVar;

        return features;
    }

    private static FlashFileFeatures BuildFlashFeatures(ReadOnlySpan<byte> headBytes, RegionStats headStats, long fileSize,
        double headBlockEntropyMin, double headBlockEntropyMax, double headBlockEntropyMean, double headBlockEntropyVar,
        double tailBlockEntropyMin, double tailBlockEntropyMax, double tailBlockEntropyMean, double tailBlockEntropyVar)
    {
        var features = new FlashFileFeatures { FileSize = fileSize };

        if (headBytes.Length == 0)
            return features;

        int headLen = headBytes.Length;
        Span<long> headCounts = stackalloc long[256];
        headStats.Counts.CopyTo(headCounts);

        ByteAnalysisHelper.ComputeStatsSummary(headCounts, headLen,
            out int uniqueBytes, out double mostCommonByteRatio, out double zeroByteRatio);

        ByteAnalysisHelper.ComputeByteMoments(headCounts, headLen,
            out double meanByteValue, out double byteValueVariance,
            out double skewness, out double kurtosis);

        ByteAnalysisHelper.ComputeByteHistogram32(headCounts, headLen, features.ByteHistogram32);
        ByteAnalysisHelper.ComputeByteRangeRatios(headCounts, headLen,
            out double lowByteRatio, out double printableAsciiRatio, out double extendedAsciiRatio);

        features.UniqueBytes = uniqueBytes;
        features.MostCommonByteRatio = mostCommonByteRatio;
        features.ZeroByteRatio = zeroByteRatio;
        features.HighEntropyRatio = (double)headStats.HighByteCount / headLen;
        features.Entropy = ByteAnalysisHelper.ComputeEntropy(headCounts, headLen);
        features.PrintableCharRatio = (double)headStats.PrintableCount / headLen;
        features.ControlCharRatio = (double)headStats.ControlCount / headLen;
        features.WhitespaceRatio = (double)headStats.WhitespaceCount / headLen;
        features.LetterRatio = (double)headStats.LetterCount / headLen;
        features.DigitRatio = (double)headStats.DigitCount / headLen;
        features.MaxZeroByteRun = headStats.MaxZeroRun;
        features.MeanByteValue = meanByteValue;
        features.ByteValueVariance = byteValueVariance;
        features.ByteDistributionSkewness = skewness;
        features.ByteDistributionKurtosis = kurtosis;
        features.MeanZeroRunLength = headStats.ZeroRunCount > 0 ? (double)headStats.TotalZeroRunLength / headStats.ZeroRunCount : 0;
        features.ZeroRunCount = headStats.ZeroRunCount;

        features.LowByteRatio = lowByteRatio;
        features.PrintableAsciiRatio = printableAsciiRatio;
        features.ExtendedAsciiRatio = extendedAsciiRatio;
        features.MaxNonZeroByteRun = headStats.MaxNonZeroRun;
        features.MeanNonZeroRunLength = headStats.NonZeroRunCount > 0 ? (double)headStats.TotalNonZeroRunLength / headStats.NonZeroRunCount : 0;

        features.HeadBlockEntropyMin = headBlockEntropyMin;
        features.HeadBlockEntropyMax = headBlockEntropyMax;
        features.HeadBlockEntropyMean = headBlockEntropyMean;
        features.HeadBlockEntropyVar = headBlockEntropyVar;
        features.TailBlockEntropyMin = tailBlockEntropyMin;
        features.TailBlockEntropyMax = tailBlockEntropyMax;
        features.TailBlockEntropyMean = tailBlockEntropyMean;
        features.TailBlockEntropyVar = tailBlockEntropyVar;

        FlashFeatureExtractor.ParsePeHeader(headBytes, features);

        return features;
    }

    private static ProRawStatFeatures BuildProRawStatFeatures(RegionStats headStats, RegionStats midStats, RegionStats tailStats, int fileSize)
    {
        var result = new ProRawStatFeatures();
        FillSectionFromStats(headStats, fileSize, result.Features, 0);
        FillSectionFromStats(midStats, fileSize, result.Features, ProRawStatFeatures.FeaturesPerSection);
        FillSectionFromStats(tailStats, fileSize, result.Features, ProRawStatFeatures.FeaturesPerSection * 2);
        return result;
    }

    private static void FillSectionFromStats(RegionStats stats, int fileSize, float[] destination, int offset)
    {
        int length = stats.PrintableCount + stats.ControlCount;
        if (length <= 0)
            return;

        Span<long> byteCounts = stackalloc long[256];
        stats.Counts.CopyTo(byteCounts);

        double entropy = ByteAnalysisHelper.ComputeEntropy(byteCounts, length);
        destination[offset + 0] = (float)entropy;

        for (int bin = 0; bin < 32; bin++)
        {
            long sum = 0;
            for (int j = 0; j < 8; j++)
                sum += byteCounts[bin * 8 + j];
            destination[offset + 1 + bin] = (float)sum / length;
        }

        int zeroCount = (int)byteCounts[0];
        destination[offset + 33] = (float)stats.PrintableCount / length;
        destination[offset + 34] = (float)zeroCount / length;
        destination[offset + 35] = (float)stats.HighByteCount / length;
        destination[offset + 36] = (float)stats.LetterCount / length;
        destination[offset + 37] = (float)stats.DigitCount / length;
        destination[offset + 38] = (float)stats.MaxZeroRun / length;
        destination[offset + 39] = fileSize > 0 ? (float)length / fileSize : 0f;
    }

    private static double ComputeSectionEntropy(byte[] bytes, int start, int length)
    {
        const int MaxSectionEntropyBytes = 128 * 1024;
        if (length <= MaxSectionEntropyBytes)
            return ByteAnalysisHelper.ComputeRegionEntropy(bytes, start, length);

        Span<long> counts = stackalloc long[256];
        counts.Clear();

        int step = length / MaxSectionEntropyBytes;
        int sampled = 0;
        for (int i = 0; i < MaxSectionEntropyBytes; i++)
        {
            int idx = start + i * step;
            if (idx >= start + length)
                break;
            counts[bytes[idx]]++;
            sampled++;
        }

        return sampled > 0 ? ByteAnalysisHelper.ComputeEntropy(counts, sampled) : 0;
    }

    public static float[] ExtractStructuralFeatures(byte[] bytes)
    {
        var features = new float[ProHybridFileFeatures.StructuralFeatureCount];
        if (!TryReadPeLayout(bytes, out var layout))
            return features;

        int sectionCount = Math.Max(0, layout.SectionCount);
        int parsedSections = 0;
        int executableCount = 0;
        int writableCount = 0;
        int readableCount = 0;
        int codeCount = 0;
        int initializedDataCount = 0;
        int uninitializedDataCount = 0;
        int suspiciousRwxCount = 0;
        int zeroRawCount = 0;
        int entrySectionIndex = -1;
        long lastSectionEnd = 0;

        double entropySum = 0;
        double entropySquaredSum = 0;
        double minEntropy = double.MaxValue;
        double maxEntropy = 0;
        double rawSizeSum = 0;
        double maxRawSize = 0;
        double virtualSizeSum = 0;
        double maxVirtualSize = 0;
        double rawVirtualRatioSum = 0;
        double maxRawVirtualRatio = 0;

        for (int i = 0; i < sectionCount; i++)
        {
            int sectionOffset = layout.SectionTableOffset + i * 40;
            if (sectionOffset < 0 || sectionOffset + 40 > bytes.Length)
                break;

            uint virtualSize = ReadUInt32(bytes, sectionOffset + 8);
            uint virtualAddress = ReadUInt32(bytes, sectionOffset + 12);
            uint rawSize = ReadUInt32(bytes, sectionOffset + 16);
            uint rawPointer = ReadUInt32(bytes, sectionOffset + 20);
            uint characteristics = ReadUInt32(bytes, sectionOffset + 36);

            parsedSections++;

            bool executable = (characteristics & 0x20000000) != 0;
            bool readable = (characteristics & 0x40000000) != 0;
            bool writable = (characteristics & 0x80000000) != 0;

            if (executable) executableCount++;
            if (readable) readableCount++;
            if (writable) writableCount++;
            if ((characteristics & 0x00000020) != 0) codeCount++;
            if ((characteristics & 0x00000040) != 0) initializedDataCount++;
            if ((characteristics & 0x00000080) != 0) uninitializedDataCount++;
            if (executable && writable) suspiciousRwxCount++;
            if (rawSize == 0) zeroRawCount++;

            uint effectiveVirtualSize = Math.Max(virtualSize, rawSize);
            if (entrySectionIndex < 0 &&
                layout.AddressOfEntryPoint >= virtualAddress &&
                layout.AddressOfEntryPoint < virtualAddress + effectiveVirtualSize)
            {
                entrySectionIndex = i;
            }

            int availableRawSize = 0;
            if (rawPointer < bytes.Length)
                availableRawSize = (int)Math.Min(rawSize, bytes.Length - rawPointer);

            double entropy = availableRawSize > 0
                ? ComputeSectionEntropy(bytes, (int)rawPointer, availableRawSize)
                : 0;

            entropySum += entropy;
            entropySquaredSum += entropy * entropy;
            minEntropy = Math.Min(minEntropy, entropy);
            maxEntropy = Math.Max(maxEntropy, entropy);

            rawSizeSum += rawSize;
            maxRawSize = Math.Max(maxRawSize, rawSize);
            virtualSizeSum += virtualSize;
            maxVirtualSize = Math.Max(maxVirtualSize, virtualSize);

            double rawVirtualRatio = virtualSize > 0 ? (double)rawSize / virtualSize : 0;
            rawVirtualRatioSum += rawVirtualRatio;
            maxRawVirtualRatio = Math.Max(maxRawVirtualRatio, rawVirtualRatio);

            long sectionEnd = rawPointer + rawSize;
            if (sectionEnd > lastSectionEnd)
                lastSectionEnd = sectionEnd;
        }

        int denominator = Math.Max(parsedSections, 1);
        double meanEntropy = parsedSections > 0 ? entropySum / parsedSections : 0;
        double entropyVariance = parsedSections > 0
            ? Math.Max(0, entropySquaredSum / parsedSections - meanEntropy * meanEntropy)
            : 0;
        if (minEntropy == double.MaxValue)
            minEntropy = 0;

        long overlayBytes = Math.Max(0, bytes.Length - Math.Max(lastSectionEnd, layout.SizeOfHeaders));
        double overlayRatio = bytes.Length > 0 ? (double)overlayBytes / bytes.Length : 0;
        double entryRatio = layout.SizeOfImage > 0 ? (double)layout.AddressOfEntryPoint / layout.SizeOfImage : 0;

        int idx = 0;
        features[idx++] = sectionCount;
        features[idx++] = (float)executableCount / denominator;
        features[idx++] = (float)writableCount / denominator;
        features[idx++] = (float)readableCount / denominator;
        features[idx++] = (float)codeCount / denominator;
        features[idx++] = (float)initializedDataCount / denominator;
        features[idx++] = (float)uninitializedDataCount / denominator;
        features[idx++] = suspiciousRwxCount;
        features[idx++] = (float)zeroRawCount / denominator;
        features[idx++] = entrySectionIndex >= 0 && sectionCount > 0 ? (float)(entrySectionIndex + 1) / sectionCount : 0;
        features[idx++] = (float)meanEntropy;
        features[idx++] = (float)minEntropy;
        features[idx++] = (float)maxEntropy;
        features[idx++] = (float)entropyVariance;
        features[idx++] = (float)Math.Log(rawSizeSum / denominator + 1);
        features[idx++] = (float)Math.Log(maxRawSize + 1);
        features[idx++] = (float)Math.Log(virtualSizeSum / denominator + 1);
        features[idx++] = (float)Math.Log(maxVirtualSize + 1);
        features[idx++] = (float)(rawVirtualRatioSum / denominator);
        features[idx++] = (float)maxRawVirtualRatio;
        features[idx++] = (float)Math.Log(layout.SizeOfImage + 1);
        features[idx++] = (float)Math.Log(layout.SizeOfCode + 1);
        features[idx++] = (float)Math.Log(layout.SizeOfInitializedData + 1);
        features[idx++] = (float)Math.Log(layout.SizeOfUninitializedData + 1);
        features[idx++] = layout.Subsystem;
        features[idx++] = layout.DllCharacteristics;
        features[idx++] = layout.Characteristics;
        features[idx++] = bytes.Length > 0 ? (float)layout.PeOffset / bytes.Length : 0;
        features[idx++] = bytes.Length > 0 ? (float)layout.SizeOfHeaders / bytes.Length : 0;
        features[idx++] = (float)entryRatio;
        features[idx++] = overlayBytes > 0 ? 1 : 0;
        features[idx++] = (float)overlayRatio;

        return features;
    }

    private static bool TryReadPeLayout(byte[] bytes, out PeLayout layout)
    {
        layout = default;
        if (bytes.Length < 64)
            return false;

        int peOffset = BitConverter.ToInt32(bytes, 60);
        if (peOffset < 0 || peOffset + 24 > bytes.Length || bytes[peOffset] != 'P' || bytes[peOffset + 1] != 'E')
            return false;

        ushort characteristics = ReadUInt16(bytes, peOffset + 22);
        ushort sectionCount = ReadUInt16(bytes, peOffset + 6);
        ushort optionalHeaderSize = ReadUInt16(bytes, peOffset + 20);
        int optionalHeaderOffset = peOffset + 24;
        int sectionTableOffset = optionalHeaderOffset + optionalHeaderSize;

        if (optionalHeaderOffset + 2 > bytes.Length)
            return false;

        ushort magic = ReadUInt16(bytes, optionalHeaderOffset);
        bool pe32 = magic == 0x10b;
        uint addressOfEntryPoint = ReadUInt32(bytes, optionalHeaderOffset + 16);
        uint sizeOfCode = ReadUInt32(bytes, optionalHeaderOffset + 4);
        uint sizeOfInitializedData = ReadUInt32(bytes, optionalHeaderOffset + 8);
        uint sizeOfUninitializedData = ReadUInt32(bytes, optionalHeaderOffset + 12);
        uint sizeOfImage = ReadUInt32(bytes, optionalHeaderOffset + 56);
        uint sizeOfHeaders = ReadUInt32(bytes, optionalHeaderOffset + 60);
        ushort subsystem = ReadUInt16(bytes, optionalHeaderOffset + (pe32 ? 68 : 88));
        ushort dllCharacteristics = ReadUInt16(bytes, optionalHeaderOffset + (pe32 ? 70 : 90));

        layout = new PeLayout(
            peOffset,
            sectionTableOffset,
            sectionCount,
            characteristics,
            addressOfEntryPoint,
            sizeOfImage,
            sizeOfHeaders,
            sizeOfCode,
            sizeOfInitializedData,
            sizeOfUninitializedData,
            subsystem,
            dllCharacteristics);
        return true;
    }

    private static ushort ReadUInt16(byte[] bytes, int offset)
    {
        return offset >= 0 && offset + 2 <= bytes.Length ? BitConverter.ToUInt16(bytes, offset) : (ushort)0;
    }

    private static uint ReadUInt32(byte[] bytes, int offset)
    {
        return offset >= 0 && offset + 4 <= bytes.Length ? BitConverter.ToUInt32(bytes, offset) : 0;
    }

    private readonly record struct PeLayout(
        int PeOffset,
        int SectionTableOffset,
        int SectionCount,
        ushort Characteristics,
        uint AddressOfEntryPoint,
        uint SizeOfImage,
        uint SizeOfHeaders,
        uint SizeOfCode,
        uint SizeOfInitializedData,
        uint SizeOfUninitializedData,
        ushort Subsystem,
        ushort DllCharacteristics);
}
