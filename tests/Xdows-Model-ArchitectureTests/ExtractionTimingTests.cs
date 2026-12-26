using System.Diagnostics;
using System.Runtime.InteropServices;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// 整文件特征提取的逐文件耗时（入口 --time-extraction）。
/// 从采集文件里按“大小桶 × 类别”各取若干文件，对同一份内存里的字节反复提取取最小耗时（系统缓存与 CPU 缓存都已热，
/// 只量提取本身的 CPU 开销），按桶输出 ns/byte。结果写入文件；文件已存在时视为上一份构建的结果，按同一批文件配对。
/// 只调用两个 ExtractFromBytes，换掉 Xdows-Model-Invoker.dll 即可给改动前的实现计时。
/// </summary>
internal static class ExtractionTimingTests
{
    private const long LargeFileBytes = 10L * 1024 * 1024;
    private static readonly long[] BucketUpperBounds = [64L * 1024, 512L * 1024, 1024L * 1024, LargeFileBytes, 50L * 1024 * 1024];
    private static readonly string[] BucketNames = ["<=64KB", "64KB-512KB", "512KB-1MB", "1MB-10MB", "10MB-50MB", ">50MB"];

    private sealed record Row(string Path, string ClassName, long Size, int Runs, long StandardNs, long ProNs);

    public static void Run(string resultPath, string capturePath, int filesPerBucket, int repeats)
    {
        List<Row>? previous = File.Exists(resultPath) ? Read(resultPath) : null;
        List<Row> rows = previous ?? Select(capturePath, filesPerBucket, repeats);

        // 预热分层 JIT：同一批提取函数反复跑够次数，不计入统计。
        byte[] warmUp = File.ReadAllBytes(rows[0].Path);
        long warmUpStart = Stopwatch.GetTimestamp();
        int rounds = 0;
        do
        {
            FeatureExtractor.ExtractFromBytes(warmUp).ToFloatArray();
            ProHybridFeatureExtractor.ExtractFromBytes(warmUp).ToFloatArray();
            rounds++;
        } while (rounds < 30 && Stopwatch.GetElapsedTime(warmUpStart).TotalSeconds < 5);

        for (int i = 0; i < rows.Count; i++)
        {
            Row row = rows[i];
            byte[] bytes = File.ReadAllBytes(row.Path);
            rows[i] = row with
            {
                StandardNs = Best(() => FeatureExtractor.ExtractFromBytes(bytes), row.Runs),
                ProNs = Best(() => ProHybridFeatureExtractor.ExtractFromBytes(bytes), row.Runs)
            };
        }

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(resultPath))!);
        File.WriteAllLines(resultPath, rows.Select(row => string.Join("\t", row.Path, row.ClassName, row.Size, row.Runs, row.StandardNs, row.ProNs)));
        Print(rows, previous);
        Console.WriteLine(previous == null
            ? $"TIMING: {rows.Count} 个文件的结果已写入 {resultPath}（再次运行将与这份结果配对）。"
            : $"TIMING: 本次结果已覆盖写入 {resultPath}（与上一份构建按同一批文件配对）。");
    }

    // Standard 的分段耗时（入口 --profile-standard <文件>）：整文件提取、逐字节主循环、头部 4096 块熵各自的 ns/byte，
    // 用来判断剩余时间花在哪里。
    public static void Profile(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        Best(() => FeatureExtractor.ExtractFromBytes(bytes), 3);

        Span<long> counts = stackalloc long[256];
        long loopNs = long.MaxValue, blockNs = long.MaxValue;
        for (int i = 0; i < 5; i++)
        {
            long started = Stopwatch.GetTimestamp();
            ByteAnalysisHelper.ComputeCommonStatsSpanWithBlockEntropy(bytes, counts,
                out _, out _, out _, out _, out _, out _, out _, out _, out _, out _, out _, out _, out _);
            loopNs = Math.Min(loopNs, Stopwatch.GetElapsedTime(started).Ticks * 100);

            started = Stopwatch.GetTimestamp();
            ByteAnalysisHelper.ComputeBlockEntropyStats(bytes, 4096, 128 * 1024, out _, out _, out _, out _);
            blockNs = Math.Min(blockNs, Stopwatch.GetElapsedTime(started).Ticks * 100);
        }

        long fullNs = Best(() => FeatureExtractor.ExtractFromBytes(bytes), 5);
        Console.WriteLine(
            $"PROFILE {Path.GetFileName(path)}：{bytes.Length} 字节。整文件 Standard {fullNs / (double)bytes.Length:F2} ns/byte（{fullNs / 1e6:F1} ms）；" +
            $"逐字节主循环（含 256 块熵）{loopNs / (double)bytes.Length:F2} ns/byte；头部 4096 块熵 {blockNs / 1e3:F0} us；" +
            $"其余 {(fullNs - loopNs - blockNs) / 1e3:F0} us。");

        // 与采集时相同的上下文：级联扫描之后重新整文件读入，在新缓冲上先提取一次，再重复提取，分别取最小。
        AdaptiveModelSession session = ModelInvoker.CreateAdaptiveSession();
        long afterScanNs = long.MaxValue, againNs = long.MaxValue;
        try
        {
            for (int round = 0; round < 5; round++)
            {
                session.ScanFile(path);
                byte[] fresh = File.ReadAllBytes(path);
                long started = Stopwatch.GetTimestamp();
                FeatureExtractor.ExtractFromBytes(fresh);
                afterScanNs = Math.Min(afterScanNs, Stopwatch.GetElapsedTime(started).Ticks * 100);
                for (int i = 0; i < 3; i++)
                {
                    started = Stopwatch.GetTimestamp();
                    FeatureExtractor.ExtractFromBytes(fresh);
                    againNs = Math.Min(againNs, Stopwatch.GetElapsedTime(started).Ticks * 100);
                }
            }
        }
        finally
        {
            session.Dispose();
        }

        Console.WriteLine(
            $"  级联之后新读入的缓冲：首次提取 {afterScanNs / (double)bytes.Length:F2} ns/byte，随后重复提取 {againNs / (double)bytes.Length:F2} ns/byte。");

        // 定位这种“级联之后变慢”的原因：级联之前读入的旧缓冲、新缓冲、新缓冲的副本、GC 之后的同一个新缓冲。
        byte[] last = File.ReadAllBytes(path);
        var copy = new byte[last.Length];
        Array.Copy(last, copy, last.Length);
        Console.WriteLine(
            $"  探针：旧缓冲 {Best(() => FeatureExtractor.ExtractFromBytes(bytes), 5) / (double)bytes.Length:F2} ns/byte，" +
            $"新缓冲 {Best(() => FeatureExtractor.ExtractFromBytes(last), 5) / (double)bytes.Length:F2}，" +
            $"新缓冲的副本 {Best(() => FeatureExtractor.ExtractFromBytes(copy), 5) / (double)bytes.Length:F2}，" +
            $"GC.CollectionCount(0/1/2)={GC.CollectionCount(0)}/{GC.CollectionCount(1)}/{GC.CollectionCount(2)}，" +
            $"LOH {GC.GetGCMemoryInfo().HeapSizeBytes / 1048576} MiB");
        GC.Collect();
        GC.KeepAlive(last);
        Console.WriteLine(
            $"  GC.Collect 之后：新缓冲 {Best(() => FeatureExtractor.ExtractFromBytes(last), 5) / (double)bytes.Length:F2} ns/byte，" +
            $"副本 {Best(() => FeatureExtractor.ExtractFromBytes(copy), 5) / (double)bytes.Length:F2} ns/byte，" +
            $"旧缓冲 {Best(() => FeatureExtractor.ExtractFromBytes(bytes), 5) / (double)bytes.Length:F2} ns/byte，" +
            $"LOH {GC.GetGCMemoryInfo().HeapSizeBytes / 1048576} MiB");
    }

    private static long Best<T>(Func<T> extract, int runs)
    {
        extract();
        long best = long.MaxValue;
        for (int i = 0; i < runs; i++)
        {
            long started = Stopwatch.GetTimestamp();
            extract();
            best = Math.Min(best, Stopwatch.GetElapsedTime(started).Ticks * 100);
        }
        return best;
    }

    // 每个大小桶、每个类别（黑/白/边界）各取采集顺序里的前 N 个成功读取的文件；大文件只跑两遍以控制总时长。
    private static List<Row> Select(string capturePath, int filesPerBucket, int repeats)
    {
        var taken = new Dictionary<(int Bucket, string ClassName), int>();
        var rows = new List<Row>();
        foreach ((string path, long size, string _, string className, bool standardOk) in FullFeatureCaptureTests.ReadFileList(capturePath))
        {
            if (!standardOk)
                continue;
            var key = (BucketOf(size), className);
            int takenSoFar = taken.GetValueOrDefault(key);
            if (takenSoFar >= filesPerBucket)
                continue;
            taken[key] = takenSoFar + 1;
            rows.Add(new Row(path, className, size, size > LargeFileBytes ? 2 : repeats, 0, 0));
        }

        return rows;
    }

    private static List<Row> Read(string path)
    {
        return File.ReadLines(path).Select(line =>
        {
            string[] fields = line.Split('\t');
            return new Row(fields[0], fields[1], long.Parse(fields[2]), int.Parse(fields[3]), long.Parse(fields[4]), long.Parse(fields[5]));
        }).ToList();
    }

    // 每桶的 Σ最小耗时 / Σ字节数；有上一份结果时按文件配对给出倍数，以及逐文件倍数的中位数与 P10..P90。
    private static void Print(List<Row> rows, List<Row>? previous)
    {
        foreach ((string Title, Func<Row, long> PickNs) in new (string, Func<Row, long>)[]
                 {
                     ("Standard（299 维）", row => row.StandardNs), ("Pro（5203 维）", row => row.ProNs)
                 })
        {
            Console.WriteLine($"  TIME 提取 {Title}");
            Console.WriteLine(previous == null
                ? "    桶          文件     MiB    ns/byte    us/文件"
                : "    桶          文件     MiB   之前ns/B   本次ns/B   倍数   逐文件倍数中位数(P10..P90)");
            for (int bucket = 0; bucket <= BucketUpperBounds.Length; bucket++)
            {
                Row[] current = rows.Where(row => row.Size > 0 && BucketOf(row.Size) == bucket).ToArray();
                if (current.Length == 0)
                    continue;
                long bytes = current.Sum(row => row.Size);
                double ns = current.Sum(row => (double)PickNs(row));
                if (previous == null)
                {
                    Console.WriteLine(
                        $"    {BucketNames[bucket],-10} {current.Length,6} {bytes / 1048576.0,8:F1} {ns / bytes,10:F2} {ns / current.Length / 1000,10:F1}");
                    continue;
                }

                var paired = current.Select(row => (Previous: previous.First(old => old.Path == row.Path), Current: row)).ToList();
                double oldNs = paired.Sum(pair => (double)PickNs(pair.Previous));
                double[] ratios = paired.Select(pair => (double)PickNs(pair.Previous) / Math.Max(PickNs(pair.Current), 1)).OrderBy(value => value).ToArray();
                Console.WriteLine(
                    $"    {BucketNames[bucket],-10} {current.Length,6} {bytes / 1048576.0,8:F1} {oldNs / bytes,10:F2} {ns / bytes,11:F2} " +
                    $"{oldNs / Math.Max(ns, 1),6:F2}x   {ratios[ratios.Length / 2],5:F2}x ({ratios[ratios.Length / 10],5:F2}..{ratios[Math.Min(ratios.Length - 1, ratios.Length * 9 / 10)],5:F2})");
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
