using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// Flash 分区读取的等价性检查（入口 --check-flash-region-equivalence）。
/// 分区读取只应减少 I/O，不得改变任何一个特征位：对大量真实样本断言“按路径提取（同步/异步）”与参考路径
/// “整文件读入后 <see cref="FlashFeatureExtractor.ExtractFromBytes"/>”逐位一致，并断言经
/// <see cref="ModelInvoker.ScanFile(string)"/> 得到的概率与判定同参考结果一致。
/// 参考路径 <see cref="FlashFeatureExtractor.ExtractFromBytes"/> 保持原样，也是训练端特征缓存使用的实现。
/// </summary>
internal static class FlashRegionEquivalenceTests
{
    private const int FlashRegionSize = FlashFeatureExtractor.FlashRegionSize;
    private const int BlockEntropyRegionSize = FlashFeatureExtractor.BlockEntropyRegionSize;
    private const int MidBucketUpperBound = 10 * 1024 * 1024;

    // 覆盖 64 字节、PE 签名刚好处在文件末尾、块熵区域 128KB、Flash 区域 512KB、
    // 以及“尾部窗口不再与头部重叠”（512KB + 128KB）等边界。
    private static readonly int[] BoundarySizes =
    [
        63, 64, 65, 0x83, 0x84, 0x85, 0x97, 0x98, 0xD4,
        BlockEntropyRegionSize - 1, BlockEntropyRegionSize, BlockEntropyRegionSize + 1,
        FlashRegionSize - 1, FlashRegionSize, FlashRegionSize + 1,
        FlashRegionSize + BlockEntropyRegionSize - 1,
        FlashRegionSize + BlockEntropyRegionSize,
        FlashRegionSize + BlockEntropyRegionSize + 1,
        1_048_576
    ];

    private static readonly PropertyInfo[] FeatureProperties = typeof(FlashFileFeatures)
        .GetProperties(BindingFlags.Public | BindingFlags.Instance)
        .Where(property => property.GetIndexParameters().Length == 0)
        .ToArray();

    public static void Run(string blackFolder, string whiteFolder, int uniformPerClass, int bucketPerClass, int seed)
    {
        string flashModelPath = ModelLayout.ResolveExistingModelPath(AppContext.BaseDirectory, "Xdows-Model-Flash.onnx") ??
            throw new InvalidOperationException("测试输出目录里没有 Models\\Xdows-Model-Flash.onnx。");

        var random = new Random(seed);
        var files = new List<(string Path, long Size, string Group)>();

        foreach (string folder in new[] { blackFolder, whiteFolder })
        {
            List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                .Select(path => (path, new FileInfo(path).Length))
                .ToList();

            files.AddRange(Pick(all, random, uniformPerClass, _ => true, "uniform"));
            files.AddRange(Pick(all, random, bucketPerClass,
                size => size >= FlashRegionSize && size <= MidBucketUpperBound, "512KB-10MB"));
            files.AddRange(Pick(all, random, bucketPerClass, size => size > MidBucketUpperBound, ">10MB"));
            // 最大的几个文件显式纳入：它们的尾部窗口离文件头最远，窗口位置算错时最容易暴露。
            files.AddRange(all.OrderByDescending(file => file.Size).Take(5)
                .Select(file => (file.Path, file.Size, "largest")));
        }

        string boundaryDirectory = Path.Combine(Path.GetTempPath(), $"xdows-flash-region-{Guid.NewGuid():N}");
        Directory.CreateDirectory(boundaryDirectory);
        try
        {
            foreach (int size in BoundarySizes)
            {
                string path = Path.Combine(boundaryDirectory, $"{size}.bin");
                File.WriteAllBytes(path, CreateBoundaryPe(size));
                files.Add((path, size, "boundary"));
            }

            AssertEntryRejections(boundaryDirectory, flashModelPath);

            ModelInvoker.InitializeFlash();
            try
            {
                using var referenceSession = new InferenceSession(flashModelPath, ModelInvoker.CreateSessionOptions());
                var checkedPerGroup = new Dictionary<string, int>();
                var mismatchSamples = new List<string>();
                int mismatchCount = 0;
                int rejectedBoth = 0;

                foreach ((string path, long size, string group) in files)
                {
                    FlashFileFeatures? expected = LoadOrNull(() => FlashFeatureExtractor.ExtractFromBytes(File.ReadAllBytes(path)));

                    void Record(string? difference)
                    {
                        if (difference == null)
                            return;
                        mismatchCount++;
                        if (mismatchSamples.Count < 20)
                            mismatchSamples.Add($"{path} ({size} bytes, {group}): {difference}");
                    }

                    FlashFileFeatures? viaPath = LoadOrNull(() => FlashFeatureExtractor.ExtractFeatures(path));
                    FlashFileFeatures? viaPathAsync = LoadOrNull(
                        () => FlashFeatureExtractor.ExtractFeaturesAsync(path).GetAwaiter().GetResult());
                    Record(Compare("ExtractFeatures", expected, viaPath));
                    Record(Compare("ExtractFeaturesAsync", expected, viaPathAsync));

                    if (expected == null)
                    {
                        // 参考路径拒绝的文件，扫描入口必须同样以 NotSupportedException 拒绝。
                        Record(ScanRejection(path));
                        rejectedBoth++;
                        continue;
                    }

                    float[] expectedVector = expected.ToFloatArray();
                    float expectedProbability = LegacyRunProbability(referenceSession, expectedVector);
                    float probabilityViaOutputSubset = ModelInvoker.RunProbability(referenceSession, expectedVector, FeatureSchema.FlashFeatureCount);
                    if (BitConverter.SingleToInt32Bits(probabilityViaOutputSubset) != BitConverter.SingleToInt32Bits(expectedProbability))
                        Record($"RunProbability {probabilityViaOutputSubset:R} 与“取全部输出”的旧取数方式 {expectedProbability:R} 不逐位一致");

                    ScanVerdict expectedVerdict = ModelInvoker.ClassifyVerdict(
                        expectedProbability,
                        ModelInvoker.GetThreshold(ModelMode.Flash),
                        ModelInvoker.GetRecommendedThreshold(ModelMode.Flash));

                    var (verdict, probability) = ModelInvoker.ScanFile(path);
                    if (BitConverter.SingleToInt32Bits(probability) != BitConverter.SingleToInt32Bits(expectedProbability))
                        Record($"ScanFile 概率 {probability:R} != 参考 {expectedProbability:R}");
                    if (verdict != expectedVerdict)
                        Record($"ScanFile 判定 {verdict} != 参考 {expectedVerdict}");

                    // 另一个入口的 Flash 路径必须给出同一个结果。
                    var (verdictViaModelPath, probabilityViaModelPath) = ModelInvoker.ScanFileFlash(path, flashModelPath);
                    if (BitConverter.SingleToInt32Bits(probabilityViaModelPath) != BitConverter.SingleToInt32Bits(expectedProbability) ||
                        verdictViaModelPath != expectedVerdict)
                    {
                        Record($"ScanFileFlash 结果 {verdictViaModelPath}/{probabilityViaModelPath:R} 与参考不一致");
                    }

                    checkedPerGroup[group] = checkedPerGroup.GetValueOrDefault(group) + 1;
                }

                if (mismatchCount > 0)
                {
                    throw new InvalidOperationException(
                        $"Flash 分区读取与整文件参考结果不一致：{mismatchCount} 处。\n" + string.Join("\n", mismatchSamples));
                }

                string summary = string.Join(", ", checkedPerGroup.OrderBy(pair => pair.Key).Select(pair => $"{pair.Key}={pair.Value}"));
                Console.WriteLine(
                    $"PASS: Flash 分区读取与整文件参考结果逐位一致，共 {files.Count} 个文件（{summary}），两边均拒绝 {rejectedBoth} 个，不一致 0 处。");
            }
            finally
            {
                ModelInvoker.UnloadModel();
            }
        }
        finally
        {
            Directory.Delete(boundaryDirectory, recursive: true);
        }
    }

    private static IEnumerable<(string Path, long Size, string Group)> Pick(
        List<(string Path, long Size)> all, Random random, int count, Func<long, bool> predicate, string group)
    {
        var candidates = all.Where(file => predicate(file.Size)).ToList();
        random.Shuffle(CollectionsMarshal.AsSpan(candidates));
        return candidates.Take(count).Select(file => (file.Path, file.Size, group));
    }

    // 最小可识别的 PE 头；其后每个 4KB 块的取值范围都不同，任何窗口错位都会改变块熵特征。
    private static byte[] CreateBoundaryPe(int size)
    {
        var bytes = new byte[size];

        void Put(int offset, params byte[] value)
        {
            if (offset + value.Length <= size)
                value.CopyTo(bytes, offset);
        }

        if (size > 0) bytes[0] = (byte)'M';
        if (size > 1) bytes[1] = (byte)'Z';
        Put(60, BitConverter.GetBytes(0x80));                 // e_lfanew
        Put(0x80, (byte)'P', (byte)'E', (byte)0, (byte)0);
        Put(0x86, BitConverter.GetBytes((short)6));           // NumberOfSections
        Put(0x88, BitConverter.GetBytes(0x60000000u));        // TimeDateStamp
        Put(0x96, BitConverter.GetBytes((ushort)0x1022));     // Characteristics
        Put(0x98, BitConverter.GetBytes((ushort)0x10b));      // 可选头 PE32
        Put(0x98 + 60, BitConverter.GetBytes(0x400u));        // SizeOfHeaders

        for (int i = 0x100; i < size; i++)
        {
            // 乘法散列取伪随机值；取值上限 width 随块号变化，使每个块的熵都不同。
            int width = 1 + (i / 4096 * 37) % 256;
            bytes[i] = (byte)(((uint)i * 2654435761u >> 13) % width);
        }

        return bytes;
    }

    private static FlashFileFeatures? LoadOrNull(Func<FlashFileFeatures> extract)
    {
        try
        {
            return extract();
        }
        catch (NotSupportedException)
        {
            return null;
        }
    }

    /// <summary>逐位比较参考特征与待测特征。两边都拒绝视为一致；返回 null 表示一致。</summary>
    private static string? Compare(string name, FlashFileFeatures? expected, FlashFileFeatures? actual)
    {
        if (expected == null || actual == null)
        {
            if (expected == null && actual == null)
                return null;
            return $"{name}: 参考路径{(expected == null ? "拒绝" : "接受")}了该文件，按路径提取却{(actual == null ? "拒绝" : "接受")}";
        }

        foreach (PropertyInfo property in FeatureProperties)
        {
            object? left = property.GetValue(expected);
            object? right = property.GetValue(actual);
            bool equal = left switch
            {
                double expectedValue => BitConverter.DoubleToUInt64Bits(expectedValue) == BitConverter.DoubleToUInt64Bits((double)right!),
                float[] expectedHistogram => expectedHistogram.AsSpan().SequenceEqual(((float[])right!).AsSpan()),
                _ => Equals(left, right)
            };
            if (!equal)
                return $"{name}.{property.Name}: 参考 {left} != 按路径 {right}";
        }

        return null;
    }

    /// <summary>
    /// 只请求 Probability.output 之前的取数方式，原样保留：取全部图输出后用 LINQ 取第一个 float。
    /// 用来确认 <see cref="ModelInvoker.RunProbability"/> 的改动不改变结果的任何一位。
    /// </summary>
    private static float LegacyRunProbability(InferenceSession session, float[] features)
    {
        int featureCount = features.Length;
        var featuresTensor = new DenseTensor<float>(new Memory<float>(features, 0, featureCount), [1, featureCount]);
        var labelTensor = new DenseTensor<bool>(new Memory<bool>([false]), [1, 1]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("Features", featuresTensor),
            NamedOnnxValue.CreateFromTensor("Label", labelTensor)
        };

        using var results = session.Run(inputs);

        var probabilityOutput = results.FirstOrDefault(r => r.Name == "Probability.output");

        float probability = 0f;

        if (probabilityOutput != null)
        {
            var probResult = probabilityOutput.AsEnumerable<float>().ToArray();
            if (probResult.Length > 0) probability = probResult[0] * 100;
        }

        return probability;
    }

    // 返回 null 表示 ScanFile 以 NotSupportedException 拒绝了该文件（与参考路径一致）。
    private static string? ScanRejection(string path)
    {
        try
        {
            var (_, probability) = ModelInvoker.ScanFile(path);
            return $"参考路径拒绝了该文件，ScanFile 却返回了概率 {probability}";
        }
        catch (NotSupportedException)
        {
            return null;
        }
        catch (Exception ex)
        {
            return $"参考路径拒绝了该文件，ScanFile 却抛出了 {ex.GetType().Name}: {ex.Message}";
        }
    }

    // 入口行为必须与整文件读取时一致：空文件与不足 64 字节 → 不支持该文件类型；文件不存在 → FileNotFoundException。
    private static void AssertEntryRejections(string directory, string flashModelPath)
    {
        string emptyPath = Path.Combine(directory, "empty.bin");
        string tinyPath = Path.Combine(directory, "tiny.bin");
        string missingPath = Path.Combine(directory, "missing.bin");
        File.WriteAllBytes(emptyPath, []);
        File.WriteAllBytes(tinyPath, new byte[63]);

        ModelInvoker.InitializeFlash();
        try
        {
            const string unsupported = "不支持该文件类型";
            foreach ((string entry, Action<string> scan) in new (string, Action<string>)[]
                     {
                         ("ScanFile", path => ModelInvoker.ScanFile(path)),
                         ("ScanFileFlash", path => ModelInvoker.ScanFileFlash(path, flashModelPath))
                     })
            {
                ExpectRejection(entry, scan, emptyPath, typeof(NotSupportedException), unsupported);
                ExpectRejection(entry, scan, tinyPath, typeof(NotSupportedException), unsupported);
                ExpectRejection(entry, scan, missingPath, typeof(FileNotFoundException), "找不到指定文件");
            }
        }
        finally
        {
            ModelInvoker.UnloadModel();
        }

        // e_lfanew 为负的损坏文件头必须判为非 PE，而不是抛出 IndexOutOfRangeException。
        var negativeOffset = new byte[512];
        negativeOffset[0] = (byte)'M';
        negativeOffset[1] = (byte)'Z';
        BitConverter.GetBytes(-1).CopyTo(negativeOffset, 60);
        if (FeatureExtractor.IsPeFile(negativeOffset) || ByteAnalysisHelper.IsPeFileHeader(negativeOffset))
            throw new InvalidOperationException("e_lfanew 为负的文件头必须判为非 PE。");

        static void ExpectRejection(string entry, Action<string> scan, string path, Type exceptionType, string message)
        {
            string fileName = Path.GetFileName(path);
            try
            {
                scan(path);
            }
            catch (Exception ex) when (ex.GetType() == exceptionType)
            {
                if (ex.Message != message)
                    throw new InvalidOperationException($"{entry} 对 {fileName} 的异常信息变为“{ex.Message}”，期望“{message}”。");
                return;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"{entry} 对 {fileName} 抛出了 {ex.GetType().Name}，期望 {exceptionType.Name}。");
            }

            throw new InvalidOperationException($"{entry} 对 {fileName} 没有抛出 {exceptionType.Name}。");
        }
    }
}
