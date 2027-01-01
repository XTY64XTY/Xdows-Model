using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// 非 Flash 路径的特征基线（入口 --capture-full-features / --compare-full-features）。
/// 采集：按固定种子抽样真实样本（每类随机若干 + 显式纳入的大文件 + 最大的几个），附上边界尺寸的合成文件，
/// 记录 Standard（299 维）、Pro（5203 维）、级联 Pro 输入（<see cref="AdaptiveFeatureComposer.ComposePro"/>，5203 维）、
/// 级联 Flash 输入（<see cref="FlashFeatureExtractor.ExtractFeatures(string)"/>，128 维）四个向量的全部位，
/// 以及 Adaptive 级联的判定/概率/最终模式和各阶段耗时，写入采集文件。
/// 比对：按同一文件列表重新提取，要求状态与每一位都一致，并按文件大小分桶输出提取耗时（ns/byte）。
/// 优化只许省时间、不许动特征：改动前后的构建各跑一遍即可证明。
/// </summary>
internal static class FullFeatureCaptureTests
{
    private const long LargeFileBytes = 10L * 1024 * 1024;
    private const long OversizeBytes = 2L * 1024 * 1024 * 1024 + 100;
    private const long RepeatableBytes = 1024L * 1024;
    private const int FlashRegionSize = FlashFeatureExtractor.FlashRegionSize;
    private const int BlockEntropyRegionSize = FlashFeatureExtractor.BlockEntropyRegionSize;

    private static readonly string[] GroupNames = ["uniform", "large", "largest", "boundary"];

    // 覆盖 64 字节、256 与 4096 块的整数倍及 ±1、128KB 块熵区域、512KB Flash 区域及其后的尾部窗口等边界。
    private static readonly int[] BoundarySizes =
    [
        0, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097,
        BlockEntropyRegionSize - 1, BlockEntropyRegionSize, BlockEntropyRegionSize + 1,
        FlashRegionSize - 1, FlashRegionSize, FlashRegionSize + 1,
        FlashRegionSize + BlockEntropyRegionSize - 1,
        FlashRegionSize + BlockEntropyRegionSize,
        FlashRegionSize + BlockEntropyRegionSize + 1,
        1_048_576, 3_000_001
    ];

    // 全零与单一字节填充只做几个代表尺寸：块内只有一个取值，熵项的查表路径必须给出 0。
    private static readonly int[] UniformBoundarySizes = [256, 4096, BlockEntropyRegionSize, FlashRegionSize, FlashRegionSize + 1, 3_000_001];

    private static readonly long[] BucketUpperBounds = [64L * 1024, FlashRegionSize, 1024L * 1024, LargeFileBytes, 50L * 1024 * 1024];
    private static readonly string[] BucketNames = ["<=64KB", "64KB-512KB", "512KB-1MB", "1MB-10MB", "10MB-50MB", ">50MB"];

    private enum OutcomeStatus { Ok = 0, NotSupported = 1, Failed = 2 }

    private sealed class Outcome
    {
        public OutcomeStatus Status;
        public string Failure = string.Empty;           // NotSupported：异常信息；Failed：异常类型名
        public float[]? Values;                          // Status == Ok 时的特征向量
        public int Verdict, ProbabilityBits, FinalMode;  // 仅 Adaptive / Emulated
    }

    private sealed class SampleRecord
    {
        public string Path = string.Empty;
        public long Size;
        public string Group = string.Empty;
        public string ClassName = string.Empty;
        public Outcome Standard = new(), Pro = new(), CascadePro = new(), Flash = new(), Adaptive = new(), Emulated = new();
        public double StandardNs, ProNs, CascadeProNs, AdaptiveNs, ReadNs;
    }

    // 级联参考路径用到的模型会话：与 AdaptiveModelSession 的装配方式一致。
    private sealed class CascadeModels : IDisposable
    {
        public readonly TrainingConfig Config = new();
        public readonly InferenceSession Flash;
        public readonly InferenceSession Pro;
        public readonly InferenceSession? Review;
        public readonly ProEnsembleSession? Ensemble;
        public readonly int ProSingleDimension;
        public readonly float RecommendedPro;

        public CascadeModels()
        {
            string flashPath = ModelLayout.ResolveExistingModelPath(AppContext.BaseDirectory, "Xdows-Model-Flash.onnx") ??
                throw new InvalidOperationException("测试输出目录里没有 Models\\Xdows-Model-Flash.onnx。");
            string proPath = ModelLayout.ResolveExistingModelPath(AppContext.BaseDirectory, "Xdows-Model-Pro.onnx") ??
                throw new InvalidOperationException("测试输出目录里没有 Models\\Xdows-Model-Pro.onnx。");

            Flash = new InferenceSession(flashPath, ModelInvoker.CreateSessionOptions());
            string reviewPath = Path.Combine(Path.GetDirectoryName(flashPath)!, ModelLayout.AdaptiveReviewFileName);
            if (File.Exists(reviewPath))
            {
                using var options = ModelInvoker.CreateSessionOptions();
                options.IntraOpNumThreads = 1;
                Review = new InferenceSession(reviewPath, options);
            }
            Pro = new InferenceSession(proPath, ModelInvoker.CreateSessionOptions());
            int proDimension = ProEnsembleSession.ReadFeatureDimension(Pro);
            if (proDimension == FeatureSchema.ProFusionFeatureCount)
                Ensemble = new ProEnsembleSession(proPath, proDimension);
            else
                ProSingleDimension = proDimension;

            // 推荐阈值来自模型旁的清单（Adaptive 会话默认启用清单），缺失时等于固定阈值。
            RecommendedPro = (float)Config.ProThreshold;
            if (ModelInvoker.AutoThresholdSelection &&
                ModelThresholdManifest.TryLoad(proPath, nameof(ModelMode.Pro), out ModelThresholdManifest? manifest, out _) &&
                manifest != null)
            {
                RecommendedPro = (float)manifest.RecommendedThreshold;
            }
        }

        public void Dispose()
        {
            Ensemble?.Dispose();
            Review?.Dispose();
            Pro.Dispose();
            Flash.Dispose();
        }
    }

    public static void Capture(string capturePath, int uniformPerClass, string blackFolder, string whiteFolder,
        int largePerClass, int largestPerClass, int seed, int repeat)
    {
        var random = new Random(seed);
        string captureDirectory = Path.GetDirectoryName(Path.GetFullPath(capturePath)) ??
            throw new ArgumentException("采集文件必须带目录。", nameof(capturePath));
        Directory.CreateDirectory(captureDirectory);

        var files = new List<(string Path, long Size, string Group, string ClassName)>();
        foreach ((string folder, string className) in new[] { (blackFolder, "black"), (whiteFolder, "white") })
        {
            List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                .Select(path => (path, new FileInfo(path).Length))
                .ToList();

            files.AddRange(Pick(all, random, uniformPerClass, _ => true, "uniform", className));
            files.AddRange(Pick(all, random, largePerClass, size => size > LargeFileBytes, "large", className));
            // 最大的几个文件显式纳入：头部窗口之后的剩余读取量最大。
            files.AddRange(all.OrderByDescending(file => file.Size).Take(largestPerClass)
                .Select(file => (file.Path, file.Size, "largest", className)));
        }

        string boundaryDirectory = Path.Combine(captureDirectory, "boundary");
        Directory.CreateDirectory(boundaryDirectory);
        foreach ((string path, long size) in CreateBoundaryFiles(boundaryDirectory))
            files.Add((path, size, "boundary", "boundary"));

        List<SampleRecord> records = MeasureAll(files, repeat);
        using (var writer = new BinaryWriter(File.Create(capturePath)))
        {
            writer.Write(records.Count);
            foreach (SampleRecord record in records)
                WriteRecord(writer, record);
        }

        PrintTables(records, null);
        Console.WriteLine(
            $"CAPTURE: {records.Count} 个文件的特征与耗时已写入 {capturePath}（种子 {seed}，每类随机 {uniformPerClass}、" +
            $"大文件 {largePerClass}、最大 {largestPerClass}，重复 {repeat} 次取最小）。");
    }

    public static void Compare(string capturePath, int repeat, string? freshCapturePath)
    {
        List<SampleRecord> expected;
        using (var reader = new BinaryReader(File.OpenRead(capturePath)))
        {
            int count = reader.ReadInt32();
            expected = new List<SampleRecord>(count);
            for (int i = 0; i < count; i++)
                expected.Add(ReadRecord(reader));
        }

        List<SampleRecord> actual = MeasureAll(
            expected.Select(record => (record.Path, record.Size, record.Group, record.ClassName)).ToList(),
            repeat);

        // 可选：把本次的测量结果按同一格式另存，便于事后按类/按文件做配对分析。
        if (!string.IsNullOrEmpty(freshCapturePath))
        {
            using var writer = new BinaryWriter(File.Create(freshCapturePath));
            writer.Write(actual.Count);
            foreach (SampleRecord record in actual)
                WriteRecord(writer, record);
        }

        int mismatchCount = 0;
        var mismatches = new List<string>();
        var comparedPerName = new Dictionary<string, int>();
        int escalated = 0;

        for (int i = 0; i < expected.Count; i++)
        {
            SampleRecord baseline = expected[i];
            SampleRecord current = actual[i];
            if (current.Adaptive.FinalMode != (int)ModelMode.Flash && current.Adaptive.Status == OutcomeStatus.Ok)
                escalated++;

            void Record(string? difference)
            {
                if (difference == null)
                    return;
                mismatchCount++;
                if (mismatches.Count < 20)
                    mismatches.Add($"{baseline.Path} ({baseline.Size} bytes, {baseline.Group}): {difference}");
            }

            Record(CompareOutcome("Standard", baseline.Standard, current.Standard));
            Record(CompareOutcome("Pro", baseline.Pro, current.Pro));
            Record(CompareOutcome("ComposePro", baseline.CascadePro, current.CascadePro));
            Record(CompareOutcome("Flash", baseline.Flash, current.Flash));
            Record(CompareOutcome("Adaptive", baseline.Adaptive, current.Adaptive));
            Record(CompareOutcome("Emulated", baseline.Emulated, current.Emulated));
            // 从整文件提取的参考向量应与级联的分区读取结果一致。
            Record(CompareOutcome("Adaptive(级联) vs Emulated(参考)", current.Emulated, current.Adaptive));

            comparedPerName["Standard"] = comparedPerName.GetValueOrDefault("Standard") + (current.Standard.Status == OutcomeStatus.Ok ? 1 : 0);
            comparedPerName["Pro"] = comparedPerName.GetValueOrDefault("Pro") + (current.Pro.Status == OutcomeStatus.Ok ? 1 : 0);
            comparedPerName["ComposePro"] = comparedPerName.GetValueOrDefault("ComposePro") + (current.CascadePro.Status == OutcomeStatus.Ok ? 1 : 0);
            comparedPerName["Flash"] = comparedPerName.GetValueOrDefault("Flash") + (current.Flash.Status == OutcomeStatus.Ok ? 1 : 0);
            comparedPerName["Adaptive"] = comparedPerName.GetValueOrDefault("Adaptive") + (current.Adaptive.Status == OutcomeStatus.Ok ? 1 : 0);
        }

        PrintTables(actual, expected);

        if (mismatchCount > 0)
        {
            throw new InvalidOperationException(
                $"非 Flash 路径的特征与基线不一致：{mismatchCount} 处。\n" + string.Join("\n", mismatches));
        }

        string summary = string.Join(", ", comparedPerName.Select(pair => $"{pair.Key}={pair.Value}"));
        Console.WriteLine(
            $"PASS: Standard/Pro/级联输入向量与 Adaptive 结果同基线逐位一致，共 {expected.Count} 个文件（{summary}），" +
            $"其中 {escalated} 个进入复核，不一致 0 处。");
    }

    // D2：级联升级到 Pro 时由“已读的 head + 续读”拼出的整文件缓冲（AdaptiveModelSession.ReadWholeFile），
    // 对采集文件里的全部文件外加另一批随机文件，必须与 File.ReadAllBytes 逐字节相同；两边失败时异常类型也要相同。
    public static void CheckWholeFileRead(string capturePath, int extraPerClass, string blackFolder, string whiteFolder,
        int extraLargePerClass, int seed)
    {
        List<SampleRecord> captured = ReadAll(capturePath);
        var files = captured.Select(record => (record.Path, record.Size, record.Group)).ToList();

        var random = new Random(seed + 1);
        foreach (string folder in new[] { blackFolder, whiteFolder })
        {
            List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                .Select(path => (path, new FileInfo(path).Length))
                .ToList();
            files.AddRange(Pick(all, random, extraPerClass, _ => true, "extra", "extra").Select(file => (file.Path, file.Size, file.Group)));
            files.AddRange(Pick(all, random, extraLargePerClass, size => size > LargeFileBytes, "extra-large", "extra").Select(file => (file.Path, file.Size, file.Group)));
        }

        int checkedCount = 0, reusedHead = 0, failedBoth = 0;
        var mismatches = new List<string>();
        foreach ((string path, long _, string _) in files)
        {
            string? difference = CheckReadWholeFile(path, out bool reused);
            if (difference == null)
            {
                checkedCount++;
                reusedHead += reused ? 1 : 0;
                continue;
            }

            if (difference == FailedBoth)
            {
                checkedCount++;
                failedBoth++;
                continue;
            }

            if (mismatches.Count < 20)
                mismatches.Add($"{path}: {difference}");
        }

        if (mismatches.Count > 0)
            throw new InvalidOperationException("级联的整文件缓冲与 File.ReadAllBytes 不一致：\n" + string.Join("\n", mismatches));

        Console.WriteLine(
            $"PASS: 级联升级到 Pro 时的整文件缓冲与 File.ReadAllBytes 逐字节一致，共 {checkedCount} 个文件" +
            $"（其中 {reusedHead} 个直接复用了 head，{failedBoth} 个两边同样失败），不一致 0 处。");
    }

    private const string FailedBoth = "两边同样失败";

    // 模拟级联读完 head 与 tail 之后的句柄状态，再调用 ReadWholeFile；返回 null 表示一致。
    private static string? CheckReadWholeFile(string path, out bool reusedHead)
    {
        reusedHead = false;
        byte[]? expected = null;
        string expectedFailure = string.Empty;
        try
        {
            expected = File.ReadAllBytes(path);
        }
        catch (Exception ex)
        {
            expectedFailure = ex.GetType().FullName ?? ex.GetType().Name;
        }

        byte[]? actual = null;
        string actualFailure = string.Empty;
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.SequentialScan);
            long fileSize = fs.Length;
            var headBuf = new byte[(int)Math.Min(fileSize, FlashRegionSize)];
            int headRead = 0;
            while (headRead < headBuf.Length)
            {
                int read = fs.Read(headBuf, headRead, headBuf.Length - headRead);
                if (read == 0) break;
                headRead += read;
            }
            if (headRead < headBuf.Length) Array.Resize(ref headBuf, headRead);
            if (fileSize > FlashRegionSize)
                fs.Position = fileSize - FlashRegionSize + BlockEntropyRegionSize;   // 读完 tail 之后的句柄位置

            actual = AdaptiveModelSession.ReadWholeFile(fs, headBuf, fileSize, path);
            reusedHead = ReferenceEquals(actual, headBuf);
        }
        catch (Exception ex)
        {
            actualFailure = ex.GetType().FullName ?? ex.GetType().Name;
        }

        if (expected == null || actual == null)
        {
            if (expected == null && actual == null && expectedFailure == actualFailure)
                return FailedBoth;
            return $"ReadAllBytes {(expected == null ? "失败 " + expectedFailure : "成功")}，而 ReadWholeFile " +
                   $"{(actual == null ? "失败 " + actualFailure : "成功")}";
        }

        if (expected.Length != actual.Length)
            return $"长度 {expected.Length} -> {actual.Length}";
        return expected.AsSpan().SequenceEqual(actual) ? null : $"内容不一致（长度 {actual.Length}）";
    }

    // 采集文件里的文件清单（路径、大小、分组、类别、Standard 是否成功），供计时工具复用同一批文件。
    internal static List<(string Path, long Size, string Group, string ClassName, bool StandardOk)> ReadFileList(string capturePath)
    {
        return ReadAll(capturePath)
            .Select(record => (record.Path, record.Size, record.Group, record.ClassName, record.Standard.Status == OutcomeStatus.Ok))
            .ToList();
    }

    private static List<SampleRecord> ReadAll(string capturePath)
    {
        using var reader = new BinaryReader(File.OpenRead(capturePath));
        int count = reader.ReadInt32();
        var records = new List<SampleRecord>(count);
        for (int i = 0; i < count; i++)
            records.Add(ReadRecord(reader));
        return records;
    }

    private static IEnumerable<(string Path, long Size, string Group, string ClassName)> Pick(
        List<(string Path, long Size)> all, Random random, int count, Func<long, bool> predicate, string group, string className)
    {
        var candidates = all.Where(file => predicate(file.Size)).ToList();
        random.Shuffle(CollectionsMarshal.AsSpan(candidates));
        return candidates.Take(count).Select(file => (file.Path, file.Size, Group: group, ClassName: className));
    }

    private static IEnumerable<(string Path, long Size)> CreateBoundaryFiles(string directory)
    {
        var variants = new List<(int Size, string Kind)>();
        variants.AddRange(BoundarySizes.Select(size => (size, "mixed")));
        variants.AddRange(UniformBoundarySizes.Select(size => (size, "zeros")));
        variants.AddRange(UniformBoundarySizes.Select(size => (size, "same")));

        foreach ((int size, string kind) in variants)
        {
            string path = Path.Combine(directory, $"{size:D7}-{kind}.bin");
            File.WriteAllBytes(path, CreateBoundaryPe(size, kind));
            yield return (path, size);
        }

        // 超过 2GB 的稀疏文件（只设置长度，不占磁盘空间）：整文件读入必须与基线一样以 IOException 失败。
        string oversizePath = Path.Combine(directory, "oversize.bin");
        using (var stream = new FileStream(oversizePath, FileMode.Create, FileAccess.Write, FileShare.None, 4096, FileOptions.None))
        {
            stream.SetLength(OversizeBytes);
            stream.Write(CreateBoundaryPe(0x400, "mixed"));
        }
        yield return (oversizePath, OversizeBytes);
    }

    // 最小可识别的 PE 头；mixed 之后每个 4KB 块的取值范围都不同，zeros/same 的块内只有一个取值。
    private static byte[] CreateBoundaryPe(int size, string kind)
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

        if (kind == "same")
        {
            for (int i = 0x100; i < size; i++)
                bytes[i] = 0xFF;
            return bytes;
        }

        if (kind == "zeros")
            return bytes;

        for (int i = 0x100; i < size; i++)
        {
            // 乘法散列取伪随机值；取值上限 width 随块号变化，使每个块的取值个数都不同。
            int width = 1 + (i / 4096 * 37) % 256;
            bytes[i] = (byte)(((uint)i * 2654435761u >> 13) % width);
        }

        return bytes;
    }

    private static List<SampleRecord> MeasureAll(
        List<(string Path, long Size, string Group, string ClassName)> files, int repeat)
    {
        using var models = new CascadeModels();
        var records = new List<SampleRecord>(files.Count);

        AdaptiveModelSession adaptive = ModelInvoker.CreateAdaptiveSession();
        try
        {
            WarmUp(adaptive, models);

            long started = Stopwatch.GetTimestamp();
            for (int i = 0; i < files.Count; i++)
            {
                (string path, long size, string group, string className) = files[i];
                records.Add(Measure(path, size, group, className, adaptive, models, repeat));
                if ((i + 1) % 100 == 0 || i + 1 == files.Count)
                    Console.WriteLine($"  INFO 已处理 {i + 1}/{files.Count}，用时 {Stopwatch.GetElapsedTime(started).TotalSeconds:F0}s");
            }
        }
        finally
        {
            adaptive.Dispose();
        }

        return records;
    }

    // 预热分层 JIT（升到 Tier1）与 ORT：用合成文件把整条路径反复跑够次数，这些样本不计入任何统计。
    private static void WarmUp(AdaptiveModelSession adaptive, CascadeModels models)
    {
        string warmUpDirectory = Path.Combine(Path.GetTempPath(), $"xdows-full-feature-warmup-{Guid.NewGuid():N}");
        Directory.CreateDirectory(warmUpDirectory);
        try
        {
            var warmUpFiles = new List<(string Path, byte[] Bytes)>();
            foreach ((int size, string kind) in new[] { (100_003, "mixed"), (300_001, "zeros"), (1_200_003, "mixed"), (5_000_011, "same") })
            {
                string path = Path.Combine(warmUpDirectory, $"{size}-{kind}.bin");
                File.WriteAllBytes(path, CreateBoundaryPe(size, kind));
                warmUpFiles.Add((path, File.ReadAllBytes(path)));
            }

            long started = Stopwatch.GetTimestamp();
            int rounds = 0;
            do
            {
                foreach ((string path, byte[] bytes) in warmUpFiles)
                {
                    adaptive.ScanFile(path);
                    float[] standard = FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
                    ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
                    float[] flash = FlashFeatureExtractor.ExtractFeatures(path).ToFloatArray();
                    AdaptiveFeatureComposer.ComposePro(bytes, standard, flash);
                }

                rounds++;
            } while (rounds < 40 && Stopwatch.GetElapsedTime(started).TotalSeconds < 6);
        }
        finally
        {
            Directory.Delete(warmUpDirectory, recursive: true);
        }
    }

    private static SampleRecord Measure(string path, long size, string group, string className,
        AdaptiveModelSession? adaptive, CascadeModels models, int repeat)
    {
        var record = new SampleRecord { Path = path, Size = size, Group = group, ClassName = className };

        // 级联最先执行：这是本进程第一次读这个文件，最接近冷读；其后的整文件读入与重复提取都落在系统缓存里。
        if (adaptive != null)
        {
            long started = Stopwatch.GetTimestamp();
            try
            {
                AdaptiveScanResult result = adaptive.ScanFile(path);
                record.Adaptive.Status = OutcomeStatus.Ok;
                record.Adaptive.Verdict = (int)result.Verdict;
                record.Adaptive.ProbabilityBits = BitConverter.SingleToInt32Bits(result.Probability);
                record.Adaptive.FinalMode = (int)result.FinalMode;
            }
            catch (Exception ex)
            {
                RecordFailure(record.Adaptive, ex);
            }
            record.AdaptiveNs = Stopwatch.GetElapsedTime(started).TotalNanoseconds;
        }

        byte[]? bytes = null;
        long readStart = Stopwatch.GetTimestamp();
        try
        {
            bytes = File.ReadAllBytes(path);
        }
        catch (Exception ex)
        {
            foreach (Outcome outcome in new[] { record.Standard, record.Pro, record.CascadePro })
                RecordFailure(outcome, ex);
        }
        record.ReadNs = Stopwatch.GetElapsedTime(readStart).TotalNanoseconds;

        // 不超过 1MB 的文件重复提取取最小耗时，1–10MB 的提取两次，更大的只提取一次。
        int runs = size <= RepeatableBytes ? repeat : size <= LargeFileBytes ? 2 : 1;
        float[]? standard = null;
        float[]? flash = null;
        if (bytes != null)
        {
            try
            {
                standard = Timed(() => FeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(), runs, out record.StandardNs);
                record.Standard.Values = standard;
                record.Standard.Status = OutcomeStatus.Ok;
            }
            catch (Exception ex)
            {
                RecordFailure(record.Standard, ex);
            }

            try
            {
                record.Pro.Values = Timed(() => ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray(), runs, out record.ProNs);
                record.Pro.Status = OutcomeStatus.Ok;
            }
            catch (Exception ex)
            {
                RecordFailure(record.Pro, ex);
            }
        }

        // 级联的 Flash 阶段只读头尾区域：整文件读不进来（超过 2GB）时它照样能算。
        try
        {
            flash = FlashFeatureExtractor.ExtractFeatures(path).ToFloatArray();
            record.Flash.Values = flash;
            record.Flash.Status = OutcomeStatus.Ok;
        }
        catch (Exception ex)
        {
            RecordFailure(record.Flash, ex);
        }

        if (bytes != null && standard != null && flash != null)
        {
            try
            {
                record.CascadePro.Values = Timed(
                    () => AdaptiveFeatureComposer.ComposePro(bytes, standard, flash), runs, out record.CascadeProNs);
                record.CascadePro.Status = OutcomeStatus.Ok;
            }
            catch (Exception ex)
            {
                RecordFailure(record.CascadePro, ex);
            }
        }
        else
        {
            // 级联拿不到 Flash 输入时同样到不了 Pro 阶段：ComposePro 的失败状态跟随 Flash（其次 Standard）。
            record.CascadePro.Status = record.Flash.Status != OutcomeStatus.Ok ? record.Flash.Status : record.Standard.Status;
            record.CascadePro.Failure = record.Flash.Status != OutcomeStatus.Ok ? record.Flash.Failure : record.Standard.Failure;
        }

        record.Emulated = EmulateCascade(record.Flash, record.CascadePro, models, bytes);
        return record;
    }

    // 重复提取取最小耗时；重复之间任何一位不同都说明提取不确定，直接报错。
    private static float[] Timed(Func<float[]> extract, int runs, out double bestNanoseconds)
    {
        float[] first = extract();
        bestNanoseconds = double.PositiveInfinity;
        for (int i = 0; i < runs; i++)
        {
            long started = Stopwatch.GetTimestamp();
            float[] current = extract();
            double elapsed = Stopwatch.GetElapsedTime(started).TotalNanoseconds;
            if (!MemoryMarshal.Cast<float, int>(first).SequenceEqual(MemoryMarshal.Cast<float, int>(current)))
                throw new InvalidOperationException("同一次运行里两次提取的特征向量不一致。");
            if (elapsed < bestNanoseconds)
                bestNanoseconds = elapsed;
        }

        return first;
    }

    // 按 AdaptiveModelSession.ScanFile 的判定顺序，由参考向量推出级联应得的结果。
    private static Outcome EmulateCascade(Outcome flash, Outcome cascadePro, CascadeModels models, byte[]? bytes)
    {
        var outcome = new Outcome();
        if (flash.Status != OutcomeStatus.Ok)
        {
            outcome.Status = flash.Status;
            outcome.Failure = flash.Failure;
            return outcome;
        }

        outcome.Status = OutcomeStatus.Ok;
        float flashProbability = ModelInvoker.RunProbability(models.Flash, flash.Values!, FeatureSchema.FlashFeatureCount);
        if (AdaptiveDecisionPolicy.EvaluateIntermediate(flashProbability, models.Config.FlashThreshold) !=
            AdaptiveIntermediateDecision.Escalate)
        {
            outcome.Verdict = (int)ScanVerdict.Clean;
            outcome.ProbabilityBits = BitConverter.SingleToInt32Bits(flashProbability);
            outcome.FinalMode = (int)ModelMode.Flash;
            return outcome;
        }

        if (models.Review != null && bytes != null)
        {
            var head = bytes[..Math.Min(AdaptiveReviewFeatures.WindowSize, bytes.Length)];
            var review = AdaptiveReviewFeatures.Compose(head, flash.Values!, flashProbability);
            float p = ModelInvoker.RunProbability(models.Review, review, review.Length);
            outcome.ProbabilityBits = BitConverter.SingleToInt32Bits(p);
            outcome.Verdict = (int)ModelInvoker.ClassifyVerdict(p, (float)models.Config.ProThreshold, models.RecommendedPro);
            outcome.FinalMode = (int)ModelMode.Adaptive;
            return outcome;
        }

        if (cascadePro.Status != OutcomeStatus.Ok)
        {
            outcome.Status = cascadePro.Status;
            outcome.Failure = cascadePro.Failure;
            return outcome;
        }

        float proProbability = models.Ensemble != null
            ? models.Ensemble.Predict(models.Pro, cascadePro.Values!)
            : ModelInvoker.RunProbability(models.Pro, cascadePro.Values!, models.ProSingleDimension);
        outcome.ProbabilityBits = BitConverter.SingleToInt32Bits(proProbability);
        outcome.Verdict = (int)ModelInvoker.ClassifyVerdict(proProbability, (float)models.Config.ProThreshold, models.RecommendedPro);
        outcome.FinalMode = (int)ModelMode.Pro;
        return outcome;
    }

    private static void RecordFailure(Outcome outcome, Exception ex)
    {
        outcome.Status = ex is NotSupportedException ? OutcomeStatus.NotSupported : OutcomeStatus.Failed;
        outcome.Failure = ex is NotSupportedException ? ex.Message : ex.GetType().FullName ?? ex.GetType().Name;
    }

    /// <summary>逐位比较基线与当前结果；两边以同样的方式失败视为一致。返回 null 表示一致。</summary>
    private static string? CompareOutcome(string name, Outcome expected, Outcome actual)
    {
        if (expected.Status != actual.Status)
            return $"{name}: 状态 {(OutcomeStatus)expected.Status}/{expected.Failure} -> {(OutcomeStatus)actual.Status}/{actual.Failure}";
        if (expected.Failure != actual.Failure)
            return $"{name}: 失败信息 {expected.Failure} -> {actual.Failure}";
        if (expected.Status != OutcomeStatus.Ok)
            return null;

        if ((expected.Values == null) != (actual.Values == null))
            return $"{name}: 一边有特征向量而另一边没有";
        if (expected.Values != null)
        {
            ReadOnlySpan<int> left = MemoryMarshal.Cast<float, int>(expected.Values);
            ReadOnlySpan<int> right = MemoryMarshal.Cast<float, int>(actual.Values!);
            if (left.Length != right.Length)
                return $"{name}: 维度 {left.Length} -> {right.Length}";
            for (int i = 0; i < left.Length; i++)
            {
                if (left[i] != right[i])
                    return $"{name}: 第 {i} 维 {expected.Values[i]:R} -> {actual.Values![i]:R}";
            }
        }

        if (expected.Verdict != actual.Verdict || expected.ProbabilityBits != actual.ProbabilityBits || expected.FinalMode != actual.FinalMode)
        {
            return $"{name}: 判定/概率/模式 {expected.Verdict}/{BitConverter.Int32BitsToSingle(expected.ProbabilityBits):R}/{expected.FinalMode} -> " +
                   $"{actual.Verdict}/{BitConverter.Int32BitsToSingle(actual.ProbabilityBits):R}/{actual.FinalMode}";
        }

        return null;
    }

    private static void WriteRecord(BinaryWriter writer, SampleRecord record)
    {
        writer.Write(record.Path);
        writer.Write(record.Size);
        writer.Write(record.Group);
        writer.Write(record.ClassName);
        WriteOutcome(writer, record.Standard);
        WriteOutcome(writer, record.Pro);
        WriteOutcome(writer, record.CascadePro);
        WriteOutcome(writer, record.Flash);
        WriteOutcome(writer, record.Adaptive);
        WriteOutcome(writer, record.Emulated);
        writer.Write(record.StandardNs);
        writer.Write(record.ProNs);
        writer.Write(record.CascadeProNs);
        writer.Write(record.AdaptiveNs);
        writer.Write(record.ReadNs);
    }

    private static void WriteOutcome(BinaryWriter writer, Outcome outcome)
    {
        writer.Write((int)outcome.Status);
        writer.Write(outcome.Failure);
        writer.Write(outcome.Values?.Length ?? 0);
        if (outcome.Values != null)
            writer.Write(MemoryMarshal.AsBytes<float>(outcome.Values).ToArray());
        writer.Write(outcome.Verdict);
        writer.Write(outcome.ProbabilityBits);
        writer.Write(outcome.FinalMode);
    }

    private static SampleRecord ReadRecord(BinaryReader reader)
    {
        return new SampleRecord
        {
            Path = reader.ReadString(),
            Size = reader.ReadInt64(),
            Group = reader.ReadString(),
            ClassName = reader.ReadString(),
            Standard = ReadOutcome(reader),
            Pro = ReadOutcome(reader),
            CascadePro = ReadOutcome(reader),
            Flash = ReadOutcome(reader),
            Adaptive = ReadOutcome(reader),
            Emulated = ReadOutcome(reader),
            StandardNs = reader.ReadDouble(),
            ProNs = reader.ReadDouble(),
            CascadeProNs = reader.ReadDouble(),
            AdaptiveNs = reader.ReadDouble(),
            ReadNs = reader.ReadDouble()
        };
    }

    private static Outcome ReadOutcome(BinaryReader reader)
    {
        var outcome = new Outcome
        {
            Status = (OutcomeStatus)reader.ReadInt32(),
            Failure = reader.ReadString()
        };
        int length = reader.ReadInt32();
        if (length > 0)
        {
            byte[] raw = reader.ReadBytes(length * sizeof(float));
            outcome.Values = MemoryMarshal.Cast<byte, float>(raw).ToArray();
        }
        outcome.Verdict = reader.ReadInt32();
        outcome.ProbabilityBits = reader.ReadInt32();
        outcome.FinalMode = reader.ReadInt32();
        return outcome;
    }

    private static int BucketIndex(long size)
    {
        for (int i = 0; i < BucketUpperBounds.Length; i++)
        {
            if (size <= BucketUpperBounds[i])
                return i;
        }
        return BucketUpperBounds.Length;
    }

    private sealed class Bucket
    {
        public int Files, StandardOk, ProOk, Escalated;
        public long Bytes;
        public double StandardNs, ProNs, CascadeProNs, AdaptiveNs, ReadNs;
    }

    // 当前（base == null 时只此一份）与基线按大小分桶的耗时对照：提取用最小耗时的总和除以总字节数。
    private static void PrintTables(List<SampleRecord> current, List<SampleRecord>? baseline)
    {
        Bucket[] now = Aggregate(current);
        Bucket[]? before = baseline == null ? null : Aggregate(baseline);

        foreach ((string Title, string Key) in new[]
                 {
                     ("Standard（299 维，整文件）", "Standard"), ("Pro（5203 维，整文件）", "Pro"),
                     ("ComposePro（级联 Pro 输入）", "CascadePro"), ("Adaptive 级联整条（含文件 I/O）", "Adaptive")
                 })
        {
            Console.WriteLine($"  TIME {Title}");
            Console.WriteLine(before == null
                ? "    桶          文件     MiB     ns/byte    us/文件"
                : "    桶          文件     MiB   基线ns/B   当前ns/B   倍数   基线us/文件  当前us/文件  倍数");
            for (int i = 0; i <= BucketUpperBounds.Length; i++)
            {
                Bucket bucket = now[i];
                // 整文件读不进来的桶（例如只有超过 2GB 的文件）没有提取耗时可比。
                if (bucket.Files == 0 || bucket.Bytes == 0)
                    continue;
                Func<Bucket, double> nanoseconds = Key switch
                {
                    "Standard" => b => b.StandardNs,
                    "Pro" => b => b.ProNs,
                    "CascadePro" => b => b.CascadeProNs,
                    _ => b => b.AdaptiveNs
                };
                int count = Key switch { "Standard" => bucket.StandardOk, "Pro" => bucket.ProOk, _ => bucket.Files };
                double nowNs = nanoseconds(bucket);
                double mib = bucket.Bytes / 1048576.0;
                if (before == null)
                {
                    Console.WriteLine(
                        $"    {BucketNames[i],-10} {bucket.Files,6} {mib,8:F1} {nowNs / bucket.Bytes,10:F2} {nowNs / Math.Max(count, 1) / 1000,10:F1}");
                    continue;
                }

                Bucket old = before[i];
                double oldNs = nanoseconds(old);
                Console.WriteLine(
                    $"    {BucketNames[i],-10} {bucket.Files,6} {mib,8:F1} {oldNs / old.Bytes,10:F2} {nowNs / bucket.Bytes,11:F2} " +
                    $"{oldNs / Math.Max(nowNs, 1),6:F2}x {oldNs / Math.Max(count, 1) / 1000,12:F1} {nowNs / Math.Max(count, 1) / 1000,12:F1} " +
                    $"{oldNs / Math.Max(nowNs, 1),6:F2}x");
            }
        }

        int escalatedTotal = now.Sum(bucket => bucket.Escalated);
        double readMiB = now.Sum(bucket => bucket.Bytes) / 1048576.0;
        double readNs = now.Sum(bucket => bucket.ReadNs);
        Console.WriteLine(
            $"  TIME 整文件读入（级联之后、系统缓存已热）：{readMiB:F0} MiB，{readNs / 1e6:F0} ms，" +
            $"进入复核的文件 {escalatedTotal} 个。");
    }

    private static Bucket[] Aggregate(List<SampleRecord> records)
    {
        var buckets = new Bucket[BucketUpperBounds.Length + 1];
        for (int i = 0; i < buckets.Length; i++)
            buckets[i] = new Bucket();

        foreach (SampleRecord record in records)
        {
            Bucket bucket = buckets[BucketIndex(record.Size)];
            bucket.Files++;
            if (record.Standard.Status != OutcomeStatus.Ok)
                continue;

            bucket.Bytes += record.Size;
            bucket.StandardOk++;
            bucket.ProOk += record.Pro.Status == OutcomeStatus.Ok ? 1 : 0;
            bucket.Escalated += record.Adaptive.FinalMode != (int)ModelMode.Flash ? 1 : 0;
            bucket.StandardNs += record.StandardNs;
            bucket.ProNs += record.ProNs;
            bucket.CascadeProNs += record.CascadeProNs;
            bucket.AdaptiveNs += record.AdaptiveNs;
            bucket.ReadNs += record.ReadNs;
        }

        return buckets;
    }
}
