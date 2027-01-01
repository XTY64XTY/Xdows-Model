using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Xdows_Model_Invoker;

if (args.Length is < 2 or > 3)
    throw new ArgumentException("AdaptiveDataset <Flash index.json> <new output directory> [workers]");
var options = new ParallelOptions { MaxDegreeOfParallelism = args.Length == 3 ? int.Parse(args[2]) : 4 };
using var input = File.OpenRead(args[0]);
var cache = JsonSerializer.Deserialize<FlashCache>(input);
if (cache is not { ModelType: "Flash", FeatureSchemaVersion: 5, FeatureCount: 128, Entries.Length: > 0 })
    throw new InvalidDataException("Expected a Flash v5 cache");
var entries = cache.Entries;
Directory.CreateDirectory(args[1]);
using var output = File.Open(Path.Combine(args[1], "review-v1.f32"), FileMode.CreateNew, FileAccess.Write);
var timer = Stopwatch.StartNew();
for (int start = 0; start < entries.Length; start += 256)
{
    var batch = new float[Math.Min(256, entries.Length - start)][];
    Parallel.For(0, batch.Length, options, i =>
    {
        var entry = entries[start + i];
        using var file = File.OpenRead(entry.SourcePath);
        if (file.Length != entry.FileSize || File.GetLastWriteTimeUtc(entry.SourcePath).Ticks != entry.LastWriteUtcTicks)
            throw new InvalidDataException($"Source changed at index {start + i}");
        var bytes = GC.AllocateUninitializedArray<byte>((int)Math.Min(file.Length, AdaptiveReviewFeatures.WindowSize));
        file.ReadExactly(bytes);
        batch[i] = new float[AdaptiveReviewFeatures.ContextCount + AdaptiveReviewFeatures.TokenCount];
        AdaptiveReviewFeatures.WriteContext(bytes, batch[i].AsSpan(0, AdaptiveReviewFeatures.ContextCount));
        AdaptiveReviewFeatures.WriteTokens(bytes, batch[i].AsSpan(AdaptiveReviewFeatures.ContextCount));
    });
    foreach (var row in batch)
        output.Write(MemoryMarshal.AsBytes(row.AsSpan()));
    if (start % 4096 == 0 || start + batch.Length == entries.Length)
        Console.WriteLine($"{start + batch.Length}/{entries.Length} {timer.Elapsed.TotalSeconds:F1}s");
}
input.Position = 0;
File.WriteAllText(Path.Combine(args[1], "index.sha256"), Convert.ToHexStringLower(SHA256.HashData(input)));

record FlashCache(string ModelType, int FeatureSchemaVersion, int FeatureCount, Source[] Entries);
record Source(string SourcePath, long FileSize, long LastWriteUtcTicks);
