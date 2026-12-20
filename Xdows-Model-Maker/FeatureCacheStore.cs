using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Maker;

internal enum FeatureCacheModelType
{
    Flash,
    Standard,
    Pro
}

internal sealed class ModelFeatureCacheResult
{
    public required IReadOnlyList<ProFeatureCacheEntry> Entries { get; init; }
    public int ReusedCount { get; init; }
    public int ExtractedCount { get; init; }
    public int FailedCount { get; init; }
    public bool CacheMatched { get; init; }
    public TimeSpan Elapsed { get; init; }
}

/// <summary>
/// 按模型类型持久化的特征缓存。每 500 个样本的特征向量合并压缩为一个分片，
/// 模型目录下的 index.json 记录全部源文件到分片位置的映射。
/// </summary>
internal sealed class FeatureCacheStore
{
    private const int ShardCapacity = 500;
    private const int IndexSchemaVersion = 1;

    /// <summary>修订号 1 沿用旧的缓存键格式（不含修订后缀），避免引入显式修订号时让已有缓存立即失效。</summary>
    private const int LegacyKeyExtractorRevision = 1;
    private const int ShardFormatVersion = 1;
    private const uint ShardMagic = 0x31534658; // XFS1
    private const string IndexFileName = "index.json";
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = false };
    private readonly string _rootDirectory;

    public FeatureCacheStore(string rootDirectory)
    {
        _rootDirectory = rootDirectory;
    }

    public ModelFeatureCacheResult LoadOrExtract(
        FeatureCacheModelType modelType,
        IReadOnlyList<FileData> files,
        Func<byte[], float[]> extractor,
        Action<int, int>? progress = null)
    {
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        string modelName = modelType.ToString();
        int featureCount = ResolveFeatureCount(modelType);
        string layoutHash = ResolveLayoutHash(modelType, featureCount);
        string typeDirectory = Path.Combine(_rootDirectory, "data", modelName);
        string indexPath = Path.Combine(typeDirectory, IndexFileName);
        Directory.CreateDirectory(typeDirectory);

        FeatureCacheIndex? loadedIndex = null;
        bool cacheMatched = false;
        if (File.Exists(indexPath))
        {
            try
            {
                loadedIndex = JsonSerializer.Deserialize<FeatureCacheIndex>(
                    File.ReadAllText(indexPath), JsonOptions);
            }
            catch (JsonException)
            {
                loadedIndex = null;
            }

            if (loadedIndex != null && IsCompatible(loadedIndex, modelName, featureCount, layoutHash))
                cacheMatched = true;
            else
                loadedIndex = null;
        }

        var indexEntries = new Dictionary<string, FeatureCacheIndexEntry>(StringComparer.OrdinalIgnoreCase);
        if (cacheMatched && loadedIndex != null)
        {
            foreach (FeatureCacheIndexEntry entry in loadedIndex.Entries)
                indexEntries[entry.SourcePath] = entry;
        }

        int fileCount = files.Count;
        var fileSizes = new long[fileCount];
        var fileTicks = new long[fileCount];
        Parallel.For(0, fileCount, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount)
        }, index =>
        {
            fileSizes[index] = SafeFileSize(files[index].FilePath);
            fileTicks[index] = SafeLastWriteUtcTicks(files[index].FilePath);
        });

        var results = new ProFeatureCacheEntry?[fileCount];
        var hits = new FeatureCacheIndexEntry?[fileCount];
        var misses = new List<int>();
        for (int index = 0; index < fileCount; index++)
        {
            FileData file = files[index];
            if (cacheMatched &&
                indexEntries.TryGetValue(file.FilePath, out FeatureCacheIndexEntry? entry) &&
                entry.FeatureCount == featureCount &&
                entry.EntryIndex >= 0 &&
                entry.FileSize == fileSizes[index] &&
                entry.LastWriteUtcTicks == fileTicks[index] &&
                ShardFileExists(typeDirectory, entry.ShardFile))
            {
                hits[index] = entry;
            }
            else
            {
                misses.Add(index);
            }
        }

        int reusedCount = 0;
        var hitsByShard = new Dictionary<string, List<int>>(StringComparer.OrdinalIgnoreCase);
        for (int index = 0; index < fileCount; index++)
        {
            FeatureCacheIndexEntry? entry = hits[index];
            if (entry == null)
                continue;
            if (!hitsByShard.TryGetValue(entry.ShardFile, out List<int>? list))
            {
                list = new List<int>();
                hitsByShard[entry.ShardFile] = list;
            }
            list.Add(index);
        }

        object missLock = new();
        Parallel.ForEach(hitsByShard, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount)
        }, group =>
        {
            var slots = new List<int>();
            foreach (int fileIndex in group.Value)
            {
                FeatureCacheIndexEntry entry = hits[fileIndex]!;
                if (!slots.Contains(entry.EntryIndex))
                    slots.Add(entry.EntryIndex);
            }

            Dictionary<int, float[]> loaded;
            try
            {
                loaded = ReadShardSlots(
                    Path.Combine(typeDirectory, group.Key),
                    slots,
                    featureCount);
            }
            catch
            {
                lock (missLock)
                    misses.AddRange(group.Value);
                return;
            }

            foreach (int fileIndex in group.Value)
            {
                FeatureCacheIndexEntry entry = hits[fileIndex]!;
                if (loaded.TryGetValue(entry.EntryIndex, out float[]? features) &&
                    features.Length == featureCount)
                {
                    FileData file = files[fileIndex];
                    results[fileIndex] = new ProFeatureCacheEntry(
                        file.FilePath, file.Label, features, entry.ContentHash);
                    Interlocked.Increment(ref reusedCount);
                }
                else
                {
                    lock (missLock)
                        misses.Add(fileIndex);
                }
            }
        });

        var extracted = new List<ExtractedSample>();
        int failedCount = 0;
        int completedCount = reusedCount;
        long lastProgressTick = 0;
        var extractedLock = new object();
        progress?.Invoke(completedCount, fileCount);
        Parallel.ForEach(misses, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount)
        }, fileIndex =>
        {
            FileData file = files[fileIndex];
            try
            {
                byte[] bytes = File.ReadAllBytes(file.FilePath);
                float[] features = extractor(bytes);
                if (features.Length != featureCount)
                    throw new InvalidDataException(
                        $"特征维度为 {features.Length}，期望 {featureCount}。");
                string contentHash = modelType == FeatureCacheModelType.Pro
                    ? Convert.ToHexString(SHA256.HashData(bytes))
                    : string.Empty;
                lock (extractedLock)
                    extracted.Add(new ExtractedSample(fileIndex, contentHash, features));
            }
            catch
            {
                Interlocked.Increment(ref failedCount);
            }
            finally
            {
                int done = Interlocked.Increment(ref completedCount);
                long now = System.Diagnostics.Stopwatch.GetTimestamp();
                long previous = Interlocked.Read(ref lastProgressTick);
                if (progress != null && (done == fileCount || now - previous >= System.Diagnostics.Stopwatch.Frequency / 2) &&
                    Interlocked.CompareExchange(ref lastProgressTick, now, previous) == previous)
                    progress(done, fileCount);
            }
        });
        if (misses.Count == 0)
            progress?.Invoke(fileCount, fileCount);

        extracted.Sort((left, right) => left.FileIndex.CompareTo(right.FileIndex));
        int extractedCount = extracted.Count;
        if (extracted.Count > 0)
        {
            int nextShardNumber = GetNextShardNumber(typeDirectory);
            for (int offset = 0; offset < extracted.Count; offset += ShardCapacity)
            {
                int count = Math.Min(ShardCapacity, extracted.Count - offset);
                string shardFile = $"shard-{nextShardNumber++:D6}.gz";
                var chunk = new List<ExtractedSample>(count);
                for (int i = 0; i < count; i++)
                    chunk.Add(extracted[offset + i]);

                WriteShard(Path.Combine(typeDirectory, shardFile), featureCount, chunk);

                for (int slot = 0; slot < chunk.Count; slot++)
                {
                    ExtractedSample sample = chunk[slot];
                    FileData file = files[sample.FileIndex];
                    var entry = new FeatureCacheIndexEntry
                    {
                        SourcePath = file.FilePath,
                        ContentHash = sample.ContentHash,
                        FileSize = fileSizes[sample.FileIndex],
                        LastWriteUtcTicks = fileTicks[sample.FileIndex],
                        ShardFile = shardFile,
                        EntryIndex = slot,
                        FeatureCount = featureCount
                    };
                    indexEntries[file.FilePath] = entry;
                    results[sample.FileIndex] = new ProFeatureCacheEntry(
                        file.FilePath, file.Label, sample.Features, sample.ContentHash);
                }
            }
        }

        if (cacheMatched || extractedCount > 0)
        {
            var index = new FeatureCacheIndex
            {
                SchemaVersion = IndexSchemaVersion,
                ModelType = modelName,
                FeatureSchemaVersion = FeatureSchema.Version,
                ExtractorRevision = FeatureSchema.ExtractorRevision,
                FeatureCount = featureCount,
                LayoutHash = layoutHash,
                ShardCapacity = ShardCapacity,
                Entries = indexEntries.Values
                    .OrderBy(entry => entry.SourcePath, StringComparer.OrdinalIgnoreCase)
                    .ToList()
            };
            SaveIndex(indexPath, index);
        }

        var entries = new List<ProFeatureCacheEntry>(fileCount);
        for (int index = 0; index < fileCount; index++)
        {
            if (results[index] != null)
                entries.Add(results[index]!);
        }

        stopwatch.Stop();
        return new ModelFeatureCacheResult
        {
            Entries = entries,
            ReusedCount = reusedCount,
            ExtractedCount = extractedCount,
            FailedCount = failedCount,
            CacheMatched = cacheMatched,
            Elapsed = stopwatch.Elapsed
        };
    }

    private static int ResolveFeatureCount(FeatureCacheModelType modelType) => modelType switch
    {
        FeatureCacheModelType.Flash => FlashFileFeatures.FeatureCount,
        FeatureCacheModelType.Standard => FileFeatures.FeatureCount,
        FeatureCacheModelType.Pro => ProHybridFileFeatures.FeatureCount,
        _ => throw new ArgumentOutOfRangeException(nameof(modelType))
    };

    internal static string ResolveLayoutHash(FeatureCacheModelType modelType, int featureCount)
    {
        return ResolveLayoutHash(modelType, featureCount, FeatureSchema.ExtractorRevision);
    }

    /// <summary>
    /// 缓存键 = 模型类型 + 特征布局（Schema 版本与维度，或 Pro 的布局指纹）+ 提取器修订号。
    /// 修订号 1 与引入该概念前的旧键完全一致（如 <c>flash:4:66</c>），修订号变化时追加 <c>:rN</c>，
    /// 使所有模型类型的旧缓存同时失效并重新提取。
    /// </summary>
    internal static string ResolveLayoutHash(FeatureCacheModelType modelType, int featureCount, int extractorRevision)
    {
        if (extractorRevision < 1)
            throw new ArgumentOutOfRangeException(nameof(extractorRevision), "特征提取器修订号必须为正整数。");
        string revisionSuffix = extractorRevision == LegacyKeyExtractorRevision
            ? string.Empty
            : $":r{extractorRevision}";
        if (modelType == FeatureCacheModelType.Pro)
            return ProBranches.ComputeFeatureLayoutHash() + revisionSuffix;
        return $"{modelType.ToString().ToLowerInvariant()}:{FeatureSchema.Version}:{featureCount}{revisionSuffix}";
    }

    private static bool IsCompatible(
        FeatureCacheIndex index,
        string modelName,
        int featureCount,
        string layoutHash)
    {
        // 旧版 index.json 没有 ExtractorRevision 字段（反序列化为 0），等价于基线修订号 1。
        int indexExtractorRevision = index.ExtractorRevision <= 0
            ? LegacyKeyExtractorRevision
            : index.ExtractorRevision;
        return index.SchemaVersion == IndexSchemaVersion &&
               string.Equals(index.ModelType, modelName, StringComparison.Ordinal) &&
               index.FeatureSchemaVersion == FeatureSchema.Version &&
               indexExtractorRevision == FeatureSchema.ExtractorRevision &&
               index.FeatureCount == featureCount &&
               index.ShardCapacity == ShardCapacity &&
               string.Equals(index.LayoutHash, layoutHash, StringComparison.Ordinal);
    }

    private static Dictionary<int, float[]> ReadShardSlots(
        string shardPath,
        IReadOnlyCollection<int> slotIndices,
        int expectedFeatureCount)
    {
        using FileStream stream = new(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read, 64 * 1024);
        using GZipStream gzip = new(stream, CompressionMode.Decompress);
        using BinaryReader reader = new(gzip);
        if (reader.ReadUInt32() != ShardMagic)
            throw new InvalidDataException($"特征分片 {shardPath} 的魔数无效。");
        if (reader.ReadInt32() != ShardFormatVersion)
            throw new InvalidDataException($"特征分片 {shardPath} 的版本不匹配。");
        if (reader.ReadInt32() != expectedFeatureCount)
            throw new InvalidDataException($"特征分片 {shardPath} 的特征维度不匹配。");
        int count = reader.ReadInt32();
        if (count < 1 || count > ShardCapacity)
            throw new InvalidDataException($"特征分片 {shardPath} 的样本数量无效：{count}。");

        int vectorBytes = expectedFeatureCount * sizeof(float);
        byte[] raw = reader.ReadBytes(count * vectorBytes);
        if (raw.Length != count * vectorBytes)
            throw new EndOfStreamException($"特征分片 {shardPath} 不完整。");

        var result = new Dictionary<int, float[]>(slotIndices.Count);
        foreach (int slot in slotIndices)
        {
            if (slot < 0 || slot >= count)
                throw new InvalidDataException($"特征分片 {shardPath} 的槽位越界：{slot}。");
            float[] features = new float[expectedFeatureCount];
            Buffer.BlockCopy(raw, slot * vectorBytes, features, 0, vectorBytes);
            result[slot] = features;
        }
        return result;
    }

    private static void WriteShard(string shardPath, int featureCount, IReadOnlyList<ExtractedSample> samples)
    {
        string temporaryPath = shardPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (FileStream stream = new(temporaryPath, FileMode.Create, FileAccess.Write, FileShare.None, 64 * 1024))
            using (GZipStream gzip = new(stream, CompressionLevel.Optimal))
            using (BinaryWriter writer = new(gzip))
            {
                writer.Write(ShardMagic);
                writer.Write(ShardFormatVersion);
                writer.Write(featureCount);
                writer.Write(samples.Count);
                foreach (ExtractedSample sample in samples)
                {
                    foreach (float value in sample.Features)
                        writer.Write(value);
                }
            }
            File.Move(temporaryPath, shardPath, overwrite: true);
        }
        catch
        {
            try
            {
                if (File.Exists(temporaryPath))
                    File.Delete(temporaryPath);
            }
            catch
            {
                // 临时文件清理失败不覆盖原始异常。
            }
            throw;
        }
    }

    private void SaveIndex(string indexPath, FeatureCacheIndex index)
    {
        string temporaryPath = indexPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        File.WriteAllText(temporaryPath, JsonSerializer.Serialize(index, JsonOptions));
        File.Move(temporaryPath, indexPath, overwrite: true);
    }

    private static int GetNextShardNumber(string typeDirectory)
    {
        int max = 0;
        foreach (string path in Directory.EnumerateFiles(typeDirectory, "shard-*.gz"))
        {
            string name = Path.GetFileNameWithoutExtension(path);
            if (name.Length > 6 &&
                int.TryParse(name.AsSpan(6), out int number) &&
                number > max)
            {
                max = number;
            }
        }
        return max + 1;
    }

    private static bool ShardFileExists(string typeDirectory, string shardFile)
    {
        try
        {
            return !string.IsNullOrWhiteSpace(shardFile) &&
                   File.Exists(Path.Combine(typeDirectory, shardFile));
        }
        catch
        {
            return false;
        }
    }

    private static long SafeFileSize(string path)
    {
        try { return new FileInfo(path).Length; }
        catch { return -1; }
    }

    private static long SafeLastWriteUtcTicks(string path)
    {
        try { return File.GetLastWriteTimeUtc(path).Ticks; }
        catch { return 0; }
    }

    private sealed record ExtractedSample(int FileIndex, string ContentHash, float[] Features);
}

internal sealed class FeatureCacheIndex
{
    public int SchemaVersion { get; set; }
    public string ModelType { get; set; } = string.Empty;
    public int FeatureSchemaVersion { get; set; }
    public int ExtractorRevision { get; set; }
    public int FeatureCount { get; set; }
    public string LayoutHash { get; set; } = string.Empty;
    public int ShardCapacity { get; set; }
    public List<FeatureCacheIndexEntry> Entries { get; set; } = new();
}

internal sealed class FeatureCacheIndexEntry
{
    public string SourcePath { get; set; } = string.Empty;
    public string ContentHash { get; set; } = string.Empty;
    public long FileSize { get; set; }
    public long LastWriteUtcTicks { get; set; }
    public string ShardFile { get; set; } = string.Empty;
    public int EntryIndex { get; set; }
    public int FeatureCount { get; set; }
}
