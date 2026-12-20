using System.Diagnostics;
using System.Runtime.InteropServices;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// Adaptive 级联的逐文件耗时（入口 --time-adaptive-cascade）。
/// 每个文件先在“本进程首次触碰”时扫描一次（系统缓存状态未知，最接近冷读），再重复扫描取最小耗时（系统缓存已热），
/// 按文件大小分桶输出。结果写入文件；文件已存在时视为上一份构建的结果，按同一批文件配对输出前后对比。
/// 只依赖 Invoker 的公开/内部入口，换掉 Xdows-Model-Invoker.dll 即可给改动前的实现计时。
/// </summary>
internal static class AdaptiveCascadeTimingTests
{
    private const long LargeFileBytes = 10L * 1024 * 1024;
    private static readonly long[] BucketUpperBounds = [64L * 1024, 512L * 1024, 1024L * 1024, LargeFileBytes, 50L * 1024 * 1024];
    private static readonly string[] BucketNames = ["<=64KB", "64KB-512KB", "512KB-1MB", "1MB-10MB", "10MB-50MB", ">50MB"];

    private sealed record Row(string Path, long Size, int FinalMode, long FirstNs, long WarmNs);

    public static void Run(string resultPath, int perClass, string blackFolder, string whiteFolder, int largePerClass, int seed, int warmRepeats)
    {
        List<Row>? previous = File.Exists(resultPath) ? Read(resultPath) : null;

        // 样本固定：首次运行时抽取并连同结果一起写入文件，之后的运行沿用文件里的同一批文件。
        List<(string Path, long Size)> files;
        if (previous != null)
        {
            files = previous.Select(row => (row.Path, row.Size)).ToList();
        }
        else
        {
            var random = new Random(seed);
            files = new List<(string Path, long Size)>();
            foreach (string folder in new[] { blackFolder, whiteFolder })
            {
                List<(string Path, long Size)> all = Directory.EnumerateFiles(folder)
                    .Select(path => (path, new FileInfo(path).Length))
                    .ToList();
                files.AddRange(Pick(all, random, perClass, _ => true));
                files.AddRange(Pick(all, random, largePerClass, size => size > LargeFileBytes));
            }
        }

        AdaptiveModelSession session = ModelInvoker.CreateAdaptiveSession();
        List<Row> rows = new(files.Count);
        try
        {
            // 预热 JIT 与 ORT（先于首次触碰，避免把预热算进第一个文件）。
            string warmUpPath = Path.Combine(Path.GetTempPath(), $"xdows-cascade-warmup-{Guid.NewGuid():N}.bin");
            File.WriteAllBytes(warmUpPath, CreatePe(1_200_003));
            long started = Stopwatch.GetTimestamp();
            int rounds = 0;
            do
            {
                session.ScanFile(warmUpPath);
                rounds++;
            } while (rounds < 40 && Stopwatch.GetElapsedTime(started).TotalSeconds < 3);
            File.Delete(warmUpPath);

            for (int i = 0; i < files.Count; i++)
            {
                (string path, long size) = files[i];
                long first = Stopwatch.GetTimestamp();
                int finalMode = (int)session.ScanFile(path).FinalMode;
                long firstNs = Stopwatch.GetElapsedTime(first).Ticks * 100;

                long warmNs = long.MaxValue;
                for (int repeat = 0; repeat < warmRepeats; repeat++)
                {
                    long warmStart = Stopwatch.GetTimestamp();
                    session.ScanFile(path);
                    warmNs = Math.Min(warmNs, Stopwatch.GetElapsedTime(warmStart).Ticks * 100);
                }

                rows.Add(new Row(path, size, finalMode, firstNs, warmNs));
            }
        }
        finally
        {
            session.Dispose();
        }

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(resultPath))!);
        File.WriteAllLines(resultPath, rows.Select(row => string.Join("\t", row.Path, row.Size, row.FinalMode, row.FirstNs, row.WarmNs)));

        Print(rows, previous == null ? null : rows.Select((row, i) => (Previous: previous[i], Current: row)).ToList());
        if (previous != null)
            Console.WriteLine($"TIMING: 本次结果已覆盖写入 {resultPath}（与上一份构建按同一批文件配对）。");
        else
            Console.WriteLine($"TIMING: {rows.Count} 个文件的结果已写入 {resultPath}（再次运行将与这份结果配对）。");
    }

    private static IEnumerable<(string Path, long Size)> Pick(List<(string Path, long Size)> all, Random random, int count, Func<long, bool> predicate)
    {
        var candidates = all.Where(file => predicate(file.Size)).ToList();
        random.Shuffle(CollectionsMarshal.AsSpan(candidates));
        return candidates.Take(count).Select(file => (file.Path, file.Size));
    }

    private static List<Row> Read(string path)
    {
        return File.ReadLines(path).Select(line =>
        {
            string[] fields = line.Split('\t');
            return new Row(fields[0], long.Parse(fields[1]), int.Parse(fields[2]), long.Parse(fields[3]), long.Parse(fields[4]));
        }).ToList();
    }

    // 冷（首次触碰）与热（重复取最小）两组：每桶的文件数、升级到 Pro 的个数、每文件耗时的平均与中位数；
    // 有上一份结果时按文件配对，给出总量之比与逐文件倍数的中位数。
    private static void Print(List<Row> rows, List<(Row Previous, Row Current)>? pairs)
    {
        for (int bucket = 0; bucket <= BucketUpperBounds.Length; bucket++)
        {
            Row[] current = rows.Where(row => BucketOf(row.Size) == bucket).ToArray();
            if (current.Length == 0)
                continue;
            var paired = new List<(Row Previous, Row Current)>();
            if (pairs != null)
                paired.AddRange(pairs.Where(pair => BucketOf(pair.Current.Size) == bucket));
            long bytes = current.Sum(row => row.Size);
            int escalated = current.Count(row => row.FinalMode == (int)ModelMode.Pro);
            Console.WriteLine($"  TIME Adaptive {BucketNames[bucket]}：{current.Length} 个文件（{bytes / 1048576.0:F1} MiB），升级到 Pro {escalated} 个");

            foreach ((string Title, Func<Row, long> PickNs) in new (string Title, Func<Row, long> PickNs)[]
                     {
                         ("首次触碰", row => row.FirstNs), ("热（重复取最小）", row => row.WarmNs)
                     })
            {
                double[] values = current.Select(row => PickNs(row) / 1000.0).OrderBy(value => value).ToArray();
                double sum = values.Sum();
                Console.Write($"    {Title,-12} 平均 {sum / values.Length,10:F1}us 中位数 {Median(values),10:F1}us 总 {sum / 1000,9:F0}ms");
                if (paired.Count > 0)
                {
                    double[] oldValues = paired.Select(pair => PickNs(pair.Previous) / 1000.0).OrderBy(value => value).ToArray();
                    double oldSum = oldValues.Sum();
                    double[] ratios = paired.Where(pair => PickNs(pair.Current) > 0)
                        .Select(pair => (double)PickNs(pair.Previous) / PickNs(pair.Current))
                        .OrderBy(value => value).ToArray();
                    Console.Write(
                        $"   | 之前 平均 {oldSum / oldValues.Length,10:F1}us 中位数 {Median(oldValues),10:F1}us 总 {oldSum / 1000,9:F0}ms" +
                        $"   倍数 总量 {oldSum / Math.Max(sum, 1):F2}x 中位数 {Median(ratios):F2}x");
                }
                Console.WriteLine();
            }
        }
    }

    private static double Median(double[] sorted) => sorted.Length == 0 ? 0 : sorted[sorted.Length / 2];

    private static int BucketOf(long size)
    {
        for (int i = 0; i < BucketUpperBounds.Length; i++)
        {
            if (size <= BucketUpperBounds[i])
                return i;
        }
        return BucketUpperBounds.Length;
    }

    private static byte[] CreatePe(int size)
    {
        var bytes = new byte[size];
        bytes[0] = (byte)'M';
        bytes[1] = (byte)'Z';
        BitConverter.GetBytes(0x80).CopyTo(bytes, 60);
        bytes[0x80] = (byte)'P';
        bytes[0x81] = (byte)'E';
        BitConverter.GetBytes((short)6).CopyTo(bytes, 0x86);
        BitConverter.GetBytes(0x60000000u).CopyTo(bytes, 0x88);
        BitConverter.GetBytes((ushort)0x1022).CopyTo(bytes, 0x96);
        BitConverter.GetBytes((ushort)0x10b).CopyTo(bytes, 0x98);
        BitConverter.GetBytes(0x400u).CopyTo(bytes, 0x98 + 60);
        for (int i = 0x100; i < size; i++)
            bytes[i] = (byte)(((uint)i * 2654435761u >> 13) % 251);
        return bytes;
    }
}
