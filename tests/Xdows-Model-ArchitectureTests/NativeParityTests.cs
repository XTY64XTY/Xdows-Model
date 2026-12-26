using System.Diagnostics;
using System.Runtime.InteropServices;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// Native DLL 的扫描结果留档与比对（入口 --check-native-parity）。
/// 原生侧的优化（块熵查表、分区读取的尾部窗口）不得改变任何一位结果：先用改动前的 DLL 对固定样本
/// （Flash / Pro / Adaptive 三种模式）扫描并留档，再用改动后的 DLL 扫描同一批文件，要求
/// 状态、判定、威胁标志与概率逐位一致；同时报告 Managed 与 Native 的概率差（容差 0 即要求逐位一致）。
/// 两份 DLL 分两次运行、各在自己的进程里加载，各自目录下的 onnxruntime.dll 不会混用。
/// </summary>
internal static class NativeParityTests
{
    private const long LargeFileBytes = 10L * 1024 * 1024;
    private static readonly string[] ModeNames = Enum.GetNames<ModelMode>();

    private sealed record NativeScan(
        string Path, long Size, string Group, int Mode, int Status, int Verdict, int IsThreat,
        int ProbabilityBits, string ErrorMessage, long ElapsedNs);

    [StructLayout(LayoutKind.Sequential)]
    private struct ScanResult
    {
        public int Size;
        public int Status;
        public int IsThreat;
        public float Probability;
        public IntPtr DetectionName;
        public IntPtr ErrorMessage;
        public int Verdict;
    }

    [UnmanagedFunctionPointer(CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private delegate int InitializeDelegate(string modelDirectory, int mode, out IntPtr session);

    [UnmanagedFunctionPointer(CallingConvention.StdCall, CharSet = CharSet.Unicode)]
    private delegate int ScanFileDelegate(IntPtr session, string filePath, ref ScanResult result);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    private delegate void ShutdownDelegate(IntPtr session);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    private delegate void FreeStringDelegate(IntPtr value);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool SetDllDirectory(string? lpPathName);

    // 留档文件不存在：按固定种子抽样并用 <nativeDirectory> 里的 DLL 扫描留档；
    // 已存在：用 <nativeDirectory> 里的 DLL 扫描留档里的同一批文件，与留档逐位比对，并对照 Managed 结果。
    public static void Run(string dumpPath, string nativeDirectory, int perClass, string blackFolder, string whiteFolder,
        int largePerClass, int seed)
    {
        string modelDirectory = ModelLayout.ResolveModelDirectory(AppContext.BaseDirectory);
        nativeDirectory = Path.GetFullPath(nativeDirectory);
        if (!File.Exists(Path.Combine(nativeDirectory, "Xdows-Model-Native.dll")))
            throw new InvalidOperationException($"{nativeDirectory} 里没有 Xdows-Model-Native.dll。");

        List<(string Path, long Size, string Group)> files;
        if (!File.Exists(dumpPath))
        {
            var random = new Random(seed);
            files = new List<(string Path, long Size, string Group)>();
            foreach (string folder in new[] { blackFolder, whiteFolder })
            {
                List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                    .Select(path => (path, new FileInfo(path).Length))
                    .ToList();
                files.AddRange(Pick(all, random, perClass, _ => true, "uniform"));
                files.AddRange(Pick(all, random, largePerClass, size => size > LargeFileBytes, "large"));
            }

            List<NativeScan> scans = ScanNatively(nativeDirectory, modelDirectory, files);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(dumpPath))!);
            File.WriteAllLines(dumpPath, scans.Select(Format));
            PrintTiming(scans, null);
            Console.WriteLine($"NATIVE DUMP: {scans.Count} 条扫描结果已写入 {dumpPath}（{files.Count} 个文件 × {ModeNames.Length} 种模式）。");
            return;
        }

        List<NativeScan> baseline = ReadDump(dumpPath);
        if (baseline.Count == 0 || baseline.Any(scan => !Enum.IsDefined((ModelMode)scan.Mode)))
            throw new InvalidDataException("留档为空或包含旧模式编号，请使用当前版本重新采集。");
        files = baseline.Where(scan => scan.Mode == (int)ModelMode.Flash)
            .Select(scan => (scan.Path, scan.Size, scan.Group))
            .ToList();
        List<NativeScan> current = ScanNatively(nativeDirectory, modelDirectory, files);

        int mismatchCount = 0;
        var mismatches = new List<string>();
        for (int i = 0; i < baseline.Count && i < current.Count; i++)
        {
            NativeScan expected = baseline[i];
            NativeScan actual = current[i];
            bool same = expected.Status == actual.Status && expected.Verdict == actual.Verdict &&
                        expected.IsThreat == actual.IsThreat && expected.ProbabilityBits == actual.ProbabilityBits &&
                        expected.ErrorMessage == actual.ErrorMessage;
            if (same)
                continue;

            mismatchCount++;
            if (mismatches.Count < 20)
            {
                mismatches.Add(
                    $"{actual.Path} ({actual.Size} bytes, {ModeNames[actual.Mode]}): " +
                    $"status {expected.Status}->{actual.Status}, verdict {expected.Verdict}->{actual.Verdict}, " +
                    $"threat {expected.IsThreat}->{actual.IsThreat}, " +
                    $"probability {BitConverter.Int32BitsToSingle(expected.ProbabilityBits):R}->{BitConverter.Int32BitsToSingle(actual.ProbabilityBits):R}, " +
                    $"error {expected.ErrorMessage}->{actual.ErrorMessage}");
            }
        }

        PrintTiming(current, baseline);

        List<(string Status, int Verdict, float Probability)> managed = ScanManaged(modelDirectory, files);
        Console.WriteLine("  MANAGED vs NATIVE（容差 0：概率逐位一致才算相等）");
        CompareWithManaged("留档 DLL", baseline, managed);
        CompareWithManaged("当前 DLL", current, managed, enforceParity: true);

        if (baseline.Count != current.Count || mismatchCount > 0)
        {
            throw new InvalidOperationException(
                $"Native DLL 的扫描结果与留档不一致：{mismatchCount} 处。\n" + string.Join("\n", mismatches));
        }

        Console.WriteLine(
            $"PASS: Native DLL 的扫描结果与留档逐位一致，共 {files.Count} 个文件 × {ModeNames.Length} 种模式，不一致 0 处。");
    }

    private static IEnumerable<(string Path, long Size, string Group)> Pick(
        List<(string Path, long Size)> all, Random random, int count, Func<long, bool> predicate, string group)
    {
        var candidates = all.Where(file => predicate(file.Size)).ToList();
        random.Shuffle(CollectionsMarshal.AsSpan(candidates));
        return candidates.Take(count).Select(file => (file.Path, file.Size, Group: group));
    }

    private static List<NativeScan> ScanNatively(string nativeDirectory, string modelDirectory,
        List<(string Path, long Size, string Group)> files)
    {
        SetDllDirectory(nativeDirectory);
        IntPtr library = NativeLibrary.Load(Path.Combine(nativeDirectory, "Xdows-Model-Native.dll"));
        try
        {
            var initialize = GetDelegate<InitializeDelegate>(library, "XdowsModelNativeInitialize");
            var scanFile = GetDelegate<ScanFileDelegate>(library, "XdowsModelNativeScanFile");
            var shutdown = GetDelegate<ShutdownDelegate>(library, "XdowsModelNativeShutdown");
            var freeString = GetDelegate<FreeStringDelegate>(library, "XdowsModelNativeFreeString");

            var scans = new List<NativeScan>(files.Count * ModeNames.Length);
            for (int mode = 0; mode < ModeNames.Length; mode++)
            {
                int initStatus = initialize(modelDirectory, mode, out IntPtr session);
                if (initStatus != 0 || session == IntPtr.Zero)
                    throw new InvalidOperationException($"Native 初始化失败：模式 {ModeNames[mode]}，状态 {initStatus}。");

                try
                {
                    NativeScan Scan(string path, long size, string group)
                    {
                        var result = new ScanResult { Size = Marshal.SizeOf<ScanResult>() };
                        long started = Stopwatch.GetTimestamp();
                        int status = scanFile(session, path, ref result);
                        long elapsed = Stopwatch.GetElapsedTime(started).Ticks * 100;
                        string error = ReadAndFree(freeString, result.ErrorMessage);
                        ReadAndFree(freeString, result.DetectionName);
                        return new NativeScan(path, size, group, mode, status != 0 ? status : result.Status,
                            result.Verdict, result.IsThreat, BitConverter.SingleToInt32Bits(result.Probability), error, elapsed);
                    }

                    // 预热 ORT 会话，不计入统计。
                    Scan(files[0].Path, files[0].Size, files[0].Group);
                    scans.AddRange(files.Select(file => Scan(file.Path, file.Size, file.Group)));
                }
                finally
                {
                    shutdown(session);
                }
            }

            return scans;
        }
        finally
        {
            NativeLibrary.Free(library);
            SetDllDirectory(null);
        }
    }

    private static string ReadAndFree(FreeStringDelegate freeString, IntPtr value)
    {
        if (value == IntPtr.Zero)
            return string.Empty;
        string text = Marshal.PtrToStringUni(value) ?? string.Empty;
        freeString(value);
        return text;
    }

    private static T GetDelegate<T>(IntPtr library, string name)
        where T : Delegate
    {
        return Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, name));
    }

    // 与 Invoke-NativeConsistency.ps1 相同的 Managed 入口：Flash / Pro 显式模型路径，Adaptive 走 ModelInvoker.ScanFile。
    private static List<(string Status, int Verdict, float Probability)> ScanManaged(
        string modelDirectory, List<(string Path, long Size, string Group)> files)
    {
        var results = new List<(string, int, float)>(files.Count * ModeNames.Length);
        for (int mode = 0; mode < ModeNames.Length; mode++)
        {
            try
            {
                if (mode == (int)ModelMode.Adaptive)
                    ModelInvoker.InitializeAdaptive(modelDirectory);
                try
                {
                    foreach ((string path, long _, string _) in files)
                    {
                        try
                        {
                            (ScanVerdict verdict, float probability) = (ModelMode)mode switch
                            {
                                ModelMode.Flash => ModelInvoker.ScanFileFlash(path, Path.Combine(modelDirectory, ModelLayout.FlashFileName)),
                                ModelMode.Pro => ModelInvoker.ScanFilePro(path, Path.Combine(modelDirectory, ModelLayout.ProFusionFileName)),
                                ModelMode.Adaptive => ModelInvoker.ScanFile(path),
                                _ => throw new ArgumentOutOfRangeException(nameof(mode))
                            };
                            results.Add(("ok", (int)verdict, probability));
                        }
                        catch (NotSupportedException)
                        {
                            results.Add(("unsupported", 0, 0f));
                        }
                        catch (FileNotFoundException)
                        {
                            results.Add(("notfound", 0, 0f));
                        }
                        catch (Exception ex)
                        {
                            results.Add(("error:" + ex.GetType().Name, 0, 0f));
                        }
                    }
                }
                finally
                {
                    if (mode == (int)ModelMode.Adaptive)
                        ModelInvoker.UnloadModel();
                }
            }
            catch (Exception ex)
            {
                for (int i = 0; i < files.Count; i++)
                    results.Add(("init-error:" + ex.GetType().Name, 0, 0f));
            }
        }

        return results;
    }

    // Native 的失败状态与 Managed 的异常一一对应：3 = 不支持该文件（NotSupportedException），2 = 文件不存在。
    private static void CompareWithManaged(string name, List<NativeScan> native, List<(string Status, int Verdict, float Probability)> managed, bool enforceParity = false)
    {
        int bitEqual = 0, verdictMismatch = 0, statusMismatch = 0, compared = 0;
        double maxDelta = 0;
        var examples = new List<string>();
        for (int i = 0; i < native.Count && i < managed.Count; i++)
        {
            NativeScan scan = native[i];
            (string status, int verdict, float probability) = managed[i];
            compared++;

            bool nativeFailed = scan.Status != 0;
            bool managedFailed = status != "ok";
            if (nativeFailed || managedFailed)
            {
                bool consistent = (scan.Status == 3 && status == "unsupported") || (scan.Status == 2 && status == "notfound") ||
                                  (scan.Status == 5 && status.StartsWith("error:", StringComparison.Ordinal));
                if (!consistent)
                {
                    statusMismatch++;
                    if (examples.Count < 10)
                        examples.Add($"{scan.Path} ({ModeNames[scan.Mode]}): Native status {scan.Status}/{scan.ErrorMessage} vs Managed {status}");
                }
                continue;
            }

            if (scan.Verdict != verdict || scan.IsThreat != (verdict != (int)ScanVerdict.Clean ? 1 : 0))
            {
                verdictMismatch++;
                if (examples.Count < 10)
                    examples.Add($"{scan.Path} ({ModeNames[scan.Mode]}): 判定 Native {scan.Verdict} vs Managed {(ScanVerdict)verdict}");
            }

            float nativeProbability = BitConverter.Int32BitsToSingle(scan.ProbabilityBits);
            if (BitConverter.SingleToInt32Bits(nativeProbability) == BitConverter.SingleToInt32Bits(probability))
                bitEqual++;
            double delta = Math.Abs(nativeProbability - probability);
            if (delta > maxDelta)
                maxDelta = delta;
        }

        Console.WriteLine(
            $"    {name}: 比较 {compared} 条，概率逐位一致 {bitEqual} 条，最大概率差 {maxDelta:R}，" +
            $"判定不一致 {verdictMismatch} 条，失败状态不一致 {statusMismatch} 条。");
        foreach (string example in examples)
            Console.WriteLine("      " + example);
        if (enforceParity && (native.Count != managed.Count || statusMismatch != 0 || verdictMismatch != 0 || maxDelta > 0.0001))
            throw new InvalidOperationException("当前 DLL 与托管扫描结果不一致。");
    }

    private static string Format(NativeScan scan)
    {
        // 路径里不会出现换行；其余字段以制表符分隔。
        return string.Join("\t",
            scan.Path, scan.Size, scan.Group, scan.Mode, scan.Status, scan.Verdict, scan.IsThreat,
            scan.ProbabilityBits, scan.ElapsedNs, scan.ErrorMessage.Replace('\n', ' '));
    }

    private static List<NativeScan> ReadDump(string dumpPath)
    {
        var scans = new List<NativeScan>();
        foreach (string line in File.ReadLines(dumpPath))
        {
            string[] fields = line.Split('\t');
            scans.Add(new NativeScan(fields[0], long.Parse(fields[1]), fields[2], int.Parse(fields[3]), int.Parse(fields[4]),
                int.Parse(fields[5]), int.Parse(fields[6]), int.Parse(fields[7]), fields[9], long.Parse(fields[8])));
        }

        return scans;
    }

    private static readonly long[] BucketUpperBounds = [64L * 1024, 512L * 1024, 1024L * 1024, LargeFileBytes, 50L * 1024 * 1024];
    private static readonly string[] BucketNames = ["<=64KB", "64KB-512KB", "512KB-1MB", "1MB-10MB", "10MB-50MB", ">50MB"];

    // 每种模式按文件大小分桶的扫描耗时（含文件 I/O，系统缓存状态未知）。
    private static void PrintTiming(List<NativeScan> current, List<NativeScan>? baseline)
    {
        for (int mode = 0; mode < ModeNames.Length; mode++)
        {
            Console.WriteLine($"  TIME Native {ModeNames[mode]}");
            Console.WriteLine(baseline == null
                ? "    桶          文件     MiB     ns/byte    us/文件"
                : "    桶          文件     MiB   留档ns/B   当前ns/B   倍数   留档us/文件  当前us/文件  倍数");
            for (int bucket = 0; bucket <= BucketUpperBounds.Length; bucket++)
            {
                NativeScan[] now = current.Where(scan => scan.Mode == mode && scan.Status == 0 && BucketOf(scan.Size) == bucket).ToArray();
                if (now.Length == 0 || now.Sum(scan => scan.Size) == 0)
                    continue;
                long bytes = now.Sum(scan => scan.Size);
                double nowNs = now.Sum(scan => (double)scan.ElapsedNs);
                if (baseline == null)
                {
                    Console.WriteLine(
                        $"    {BucketNames[bucket],-10} {now.Length,6} {bytes / 1048576.0,8:F1} {nowNs / bytes,10:F2} {nowNs / now.Length / 1000,10:F1}");
                    continue;
                }

                NativeScan[] old = baseline.Where(scan => scan.Mode == mode && scan.Status == 0 && BucketOf(scan.Size) == bucket).ToArray();
                double oldNs = old.Sum(scan => (double)scan.ElapsedNs);
                Console.WriteLine(
                    $"    {BucketNames[bucket],-10} {now.Length,6} {bytes / 1048576.0,8:F1} {oldNs / bytes,10:F2} {nowNs / bytes,11:F2} " +
                    $"{oldNs / Math.Max(nowNs, 1),6:F2}x {oldNs / old.Length / 1000,12:F1} {nowNs / now.Length / 1000,12:F1} " +
                    $"{oldNs / Math.Max(nowNs, 1),6:F2}x");
            }
        }
    }

    private static int BucketOf(long size)
    {
        for (int i = 0; i < BucketUpperBounds.Length; i++)
        {
            if (size <= BucketUpperBounds[i])
                return i;
        }
        return BucketUpperBounds.Length;
    }
}
