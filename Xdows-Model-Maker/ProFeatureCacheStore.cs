using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Maker;

internal enum FeatureExtractionMode
{
    Full,
    Incremental
}

internal sealed record FeatureExtractionSummary(
    int RequiredCount,
    int ExtractedCount,
    int ReusedCount,
    int RemovedCount,
    int FailedCount,
    TimeSpan Elapsed);

internal sealed class FeatureCacheCompatibilityException : InvalidOperationException
{
    public FeatureCacheCompatibilityException(string message) : base(message)
    {
    }
}

/// <summary>
/// 持久化 Pro 特征缓存。清单描述特征布局与样本来源，每个样本的特征向量单独保存为二进制文件。
/// </summary>
internal sealed class ProFeatureCacheStore
{
    private const int ManifestSchemaVersion = 1;
    private const int FeatureFileVersion = 1;
    private const uint FeatureFileMagic = 0x31465044; // DPF1
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = false };
    private readonly string _rootDirectory;
    private readonly string _manifestPath;
    private readonly string _dataDirectory;
    private readonly object _syncRoot = new();

    public ProFeatureCacheStore(string rootDirectory)
    {
        _rootDirectory = rootDirectory;
        _manifestPath = Path.Combine(rootDirectory, "features.manifest.json");
        _dataDirectory = Path.Combine(rootDirectory, "data");
    }

    public string RootDirectory => _rootDirectory;

    public FeatureCacheManifest? LoadManifest()
    {
        if (!File.Exists(_manifestPath))
            return null;

        try
        {
            FeatureCacheManifest? manifest = JsonSerializer.Deserialize<FeatureCacheManifest>(
                File.ReadAllText(_manifestPath), JsonOptions);
            if (manifest == null)
                throw new InvalidDataException("特征缓存清单为空。");
            if (manifest.SchemaVersion != ManifestSchemaVersion)
                throw new InvalidDataException($"特征缓存清单版本为 {manifest.SchemaVersion}，期望 {ManifestSchemaVersion}。");
            return manifest;
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"特征缓存清单无法解析：{ex.Message}", ex);
        }
    }

    public void EnsureCompatible(FeatureCacheManifest manifest)
    {
        if (manifest.FeatureSchemaVersion != FeatureSchema.Version ||
            manifest.FeatureCount != FeatureSchema.ProHybridFeatureCount ||
            !string.Equals(manifest.FeatureLayoutHash, ProBranches.ComputeFeatureLayoutHash(), StringComparison.Ordinal))
        {
            throw new FeatureCacheCompatibilityException(
                $"本地特征缓存与当前训练特征不匹配：缓存 Schema={manifest.FeatureSchemaVersion}/维度={manifest.FeatureCount}/布局={manifest.FeatureLayoutHash}，" +
                $"当前 Schema={FeatureSchema.Version}/维度={FeatureSchema.ProHybridFeatureCount}/布局={ProBranches.ComputeFeatureLayoutHash()}。" +
                "请先执行「全量提取特征」。");
        }
    }

    public FeatureExtractionSummary Extract(
        FeatureExtractionMode mode,
        string blackDirectory,
        string whiteDirectory)
    {
        Stopwatch stopwatch = Stopwatch.StartNew();
        Directory.CreateDirectory(_rootDirectory);
        Directory.CreateDirectory(_dataDirectory);

        FeatureCacheManifest? existing = LoadManifest();
        if (mode == FeatureExtractionMode.Incremental)
        {
            if (existing == null)
                throw new FeatureCacheCompatibilityException("本地没有特征缓存清单，无法执行增量提取。请先执行「全量提取特征」。");
            EnsureCompatible(existing);
        }

        List<RequiredSample> required = EnumerateRequiredSamples(blackDirectory, whiteDirectory);
        Dictionary<string, FeatureCacheEntry> existingByHash = (existing?.Entries ?? new List<FeatureCacheEntry>())
            .Where(entry => !string.IsNullOrWhiteSpace(entry.ContentHash))
            .GroupBy(entry => entry.ContentHash, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);
        Dictionary<string, FeatureCacheEntry> existingByPath = (existing?.Entries ?? new List<FeatureCacheEntry>())
            .GroupBy(entry => entry.SourcePath, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);

        var nextEntries = new Dictionary<string, FeatureCacheEntry>(StringComparer.OrdinalIgnoreCase);
        int extractedCount = 0;
        int reusedCount = 0;
        int failedCount = 0;
        var locks = new Dictionary<string, object>(StringComparer.OrdinalIgnoreCase);

        Parallel.ForEach(required, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount)
        }, sample =>
        {
            try
            {
                FeatureCacheEntry? reusable = null;
                if (mode == FeatureExtractionMode.Incremental &&
                    existingByPath.TryGetValue(sample.SourcePath, out FeatureCacheEntry? pathEntry) &&
                    pathEntry.FileSize == sample.FileSize &&
                    pathEntry.LastWriteUtcTicks == sample.LastWriteUtcTicks &&
                    FeatureFileExists(pathEntry))
                {
                    reusable = pathEntry;
                }
                else if (mode == FeatureExtractionMode.Incremental && TryGetFilenameHash(sample.SourcePath, out string? filenameHash) &&
                         existingByHash.TryGetValue(filenameHash, out FeatureCacheEntry? hashEntry) && FeatureFileExists(hashEntry))
                {
                    reusable = hashEntry;
                }

                string contentHash;
                string featureFileName;
                if (reusable != null)
                {
                    contentHash = reusable.ContentHash;
                    featureFileName = reusable.FeatureFileName;
                    reusedCount++;
                }
                else
                {
                    byte[] bytes = File.ReadAllBytes(sample.SourcePath);
                    contentHash = Convert.ToHexString(SHA256.HashData(bytes));
                    featureFileName = contentHash + ".bin";
                    if (existingByHash.TryGetValue(contentHash, out FeatureCacheEntry? sameContent) && FeatureFileExists(sameContent))
                    {
                        featureFileName = sameContent.FeatureFileName;
                        reusedCount++;
                    }
                    else
                    {
                        float[] features = ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
                        WriteFeatureFile(featureFileName, features);
                        extractedCount++;
                    }
                }

                FeatureCacheEntry entry = new()
                {
                    ContentHash = contentHash,
                    SourcePath = sample.SourcePath,
                    Label = sample.Label,
                    FeatureFileName = featureFileName,
                    FileSize = sample.FileSize,
                    LastWriteUtcTicks = sample.LastWriteUtcTicks,
                    FeatureCount = FeatureSchema.ProHybridFeatureCount
                };

                lock (GetEntryLock(locks, contentHash))
                    nextEntries[contentHash] = entry;
            }
            catch
            {
                Interlocked.Increment(ref failedCount);
            }
        });

        int removedCount = 0;
        if (mode == FeatureExtractionMode.Full)
        {
            foreach (FeatureCacheEntry oldEntry in existing?.Entries ?? new List<FeatureCacheEntry>())
            {
                if (!nextEntries.ContainsKey(oldEntry.ContentHash) && FeatureFileExists(oldEntry))
                {
                    TryDeleteFeatureFile(oldEntry);
                    removedCount++;
                }
            }
        }
        else
        {
            foreach (FeatureCacheEntry oldEntry in existing?.Entries ?? new List<FeatureCacheEntry>())
            {
                if (!nextEntries.ContainsKey(oldEntry.ContentHash) && FeatureFileExists(oldEntry))
                {
                    TryDeleteFeatureFile(oldEntry);
                    removedCount++;
                }
            }
        }

        var manifest = new FeatureCacheManifest
        {
            SchemaVersion = ManifestSchemaVersion,
            FeatureSchemaVersion = FeatureSchema.Version,
            FeatureCount = FeatureSchema.ProHybridFeatureCount,
            FeatureLayoutHash = ProBranches.ComputeFeatureLayoutHash(),
            Entries = nextEntries.Values.OrderBy(entry => entry.ContentHash, StringComparer.Ordinal).ToList()
        };
        SaveManifest(manifest);

        stopwatch.Stop();
        return new FeatureExtractionSummary(
            required.Count,
            extractedCount,
            reusedCount,
            removedCount,
            failedCount,
            stopwatch.Elapsed);
    }

    public IReadOnlyList<ProFeatureCacheEntry> LoadForTraining(IReadOnlyList<FileData> fileData, out int extractedCount, out int reusedCount)
    {
        Directory.CreateDirectory(_rootDirectory);
        Directory.CreateDirectory(_dataDirectory);
        FeatureCacheManifest? manifest = LoadManifest();
        bool compatible = manifest != null;
        if (manifest != null)
        {
            try
            {
                EnsureCompatible(manifest);
            }
            catch (FeatureCacheCompatibilityException)
            {
                compatible = false;
            }
        }

        Dictionary<string, FeatureCacheEntry> byPath = compatible
            ? manifest!.Entries.GroupBy(entry => entry.SourcePath, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase)
            : new Dictionary<string, FeatureCacheEntry>(StringComparer.OrdinalIgnoreCase);
        Dictionary<string, FeatureCacheEntry> byHash = compatible
            ? manifest!.Entries.GroupBy(entry => entry.ContentHash, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase)
            : new Dictionary<string, FeatureCacheEntry>(StringComparer.OrdinalIgnoreCase);

        var results = new ProFeatureCacheEntry?[fileData.Count];
        var updatedEntries = new Dictionary<string, FeatureCacheEntry>(StringComparer.OrdinalIgnoreCase);
        int extractedCountLocal = 0;
        int reusedCountLocal = 0;

        Parallel.For(0, fileData.Count, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount)
        }, index =>
        {
            try
            {
                FileData file = fileData[index];
                FeatureCacheEntry? cacheEntry = null;
                if (byPath.TryGetValue(file.FilePath, out FeatureCacheEntry? pathEntry) &&
                    pathEntry.FileSize == SafeFileSize(file.FilePath) &&
                    pathEntry.LastWriteUtcTicks == SafeLastWriteUtcTicks(file.FilePath) &&
                    FeatureFileExists(pathEntry))
                    cacheEntry = pathEntry;
                else if (!string.IsNullOrEmpty(file.ContentHash) &&
                         byHash.TryGetValue(file.ContentHash, out FeatureCacheEntry? hashEntry) && FeatureFileExists(hashEntry))
                    cacheEntry = hashEntry;
                else if (TryGetFilenameHash(file.FilePath, out string filenameHash) &&
                         byHash.TryGetValue(filenameHash, out FeatureCacheEntry? filenameEntry) && FeatureFileExists(filenameEntry))
                    cacheEntry = filenameEntry;

                float[] features;
                string? contentHash;
                if (cacheEntry != null)
                {
                    features = ReadFeatureFile(cacheEntry);
                    contentHash = cacheEntry.ContentHash;
                    Interlocked.Increment(ref reusedCountLocal);
                }
                else
                {
                    byte[] bytes = File.ReadAllBytes(file.FilePath);
                    features = ProHybridFeatureExtractor.ExtractFromBytes(bytes).ToFloatArray();
                    contentHash = file.ContentHash ?? Convert.ToHexString(SHA256.HashData(bytes));
                    WriteFeatureFile(contentHash + ".bin", features);
                    Interlocked.Increment(ref extractedCountLocal);
                }

                var entry = new FeatureCacheEntry
                {
                    ContentHash = contentHash,
                    SourcePath = file.FilePath,
                    Label = file.Label,
                    FeatureFileName = cacheEntry?.FeatureFileName ?? contentHash + ".bin",
                    FileSize = SafeFileSize(file.FilePath),
                    LastWriteUtcTicks = SafeLastWriteUtcTicks(file.FilePath),
                    FeatureCount = FeatureSchema.ProHybridFeatureCount
                };
                lock (_syncRoot)
                    updatedEntries[contentHash] = entry;
                results[index] = new ProFeatureCacheEntry(file.FilePath, file.Label, features, contentHash);
            }
            catch
            {
                // 单个不兼容样本由上层按失败样本处理。
            }
        });

        if (!compatible)
            extractedCountLocal = results.Count(entry => entry != null);
        extractedCount = extractedCountLocal;
        reusedCount = reusedCountLocal;
        SaveManifest(new FeatureCacheManifest
        {
            SchemaVersion = ManifestSchemaVersion,
            FeatureSchemaVersion = FeatureSchema.Version,
            FeatureCount = FeatureSchema.ProHybridFeatureCount,
            FeatureLayoutHash = ProBranches.ComputeFeatureLayoutHash(),
            Entries = updatedEntries.Values.OrderBy(entry => entry.ContentHash, StringComparer.Ordinal).ToList()
        });
        return results.Where(entry => entry != null).Select(entry => entry!).ToList();
    }

    private void SaveManifest(FeatureCacheManifest manifest)
    {
        lock (_syncRoot)
        {
            string temporaryPath = _manifestPath + ".tmp";
            File.WriteAllText(temporaryPath, JsonSerializer.Serialize(manifest, JsonOptions));
            File.Move(temporaryPath, _manifestPath, overwrite: true);
        }
    }

    private string GetFeaturePath(FeatureCacheEntry entry) => Path.Combine(_dataDirectory, entry.FeatureFileName);

    private bool FeatureFileExists(FeatureCacheEntry entry)
    {
        try
        {
            return File.Exists(GetFeaturePath(entry));
        }
        catch
        {
            return false;
        }
    }

    private void WriteFeatureFile(string featureFileName, float[] features)
    {
        string path = Path.Combine(_dataDirectory, featureFileName);
        string temporaryPath = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        using (FileStream stream = new(temporaryPath, FileMode.Create, FileAccess.Write, FileShare.None, 64 * 1024))
        using (BinaryWriter writer = new(stream))
        {
            writer.Write(FeatureFileMagic);
            writer.Write(FeatureFileVersion);
            writer.Write(features.Length);
            foreach (float value in features)
                writer.Write(value);
        }
        File.Move(temporaryPath, path, overwrite: true);
    }

    private float[] ReadFeatureFile(FeatureCacheEntry entry)
    {
        string path = GetFeaturePath(entry);
        using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 64 * 1024);
        using BinaryReader reader = new(stream);
        if (reader.ReadUInt32() != FeatureFileMagic)
            throw new InvalidDataException($"特征文件 {path} 的魔数无效。");
        int version = reader.ReadInt32();
        if (version != FeatureFileVersion)
            throw new InvalidDataException($"特征文件 {path} 的版本为 {version}，期望 {FeatureFileVersion}。");
        int count = reader.ReadInt32();
        if (count != FeatureSchema.ProHybridFeatureCount)
            throw new InvalidDataException($"特征文件 {path} 的维度为 {count}，期望 {FeatureSchema.ProHybridFeatureCount}。");
        byte[] featureBytes = reader.ReadBytes(count * sizeof(float));
        if (featureBytes.Length != count * sizeof(float))
            throw new EndOfStreamException($"特征文件 {path} 不完整。");
        float[] features = new float[count];
        Buffer.BlockCopy(featureBytes, 0, features, 0, featureBytes.Length);
        return features;
    }

    private void TryDeleteFeatureFile(FeatureCacheEntry entry)
    {
        try
        {
            File.Delete(GetFeaturePath(entry));
        }
        catch
        {
            // 清理失败不阻断新清单落盘，下次增量仍会重新尝试。
        }
    }

    private static List<RequiredSample> EnumerateRequiredSamples(string blackDirectory, string whiteDirectory)
    {
        var samples = new List<RequiredSample>();
        AddDirectorySamples(blackDirectory, label: true, samples);
        AddDirectorySamples(whiteDirectory, label: false, samples);
        return samples;
    }

    private static void AddDirectorySamples(string directory, bool label, List<RequiredSample> samples)
    {
        if (!Directory.Exists(directory))
            throw new DirectoryNotFoundException($"样本目录不存在：{directory}");
        foreach (string path in Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly))
        {
            FileInfo info = new(path);
            samples.Add(new RequiredSample(path, label, info.Length, info.LastWriteTimeUtc.Ticks));
        }
    }

    private static bool TryGetFilenameHash(string path, out string hash)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        if (name.Length == 64 && name.All(Uri.IsHexDigit))
        {
            hash = name.ToUpperInvariant();
            return true;
        }
        hash = string.Empty;
        return false;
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

    private static object GetEntryLock(Dictionary<string, object> locks, string key)
    {
        lock (locks)
        {
            if (!locks.TryGetValue(key, out object? value))
            {
                value = new object();
                locks.Add(key, value);
            }
            return value;
        }
    }

    private sealed record RequiredSample(
        string SourcePath,
        bool Label,
        long FileSize,
        long LastWriteUtcTicks);
}

internal sealed class FeatureCacheManifest
{
    public int SchemaVersion { get; set; }
    public int FeatureSchemaVersion { get; set; }
    public int FeatureCount { get; set; }
    public string FeatureLayoutHash { get; set; } = string.Empty;
    public List<FeatureCacheEntry> Entries { get; set; } = new();
}

internal sealed class FeatureCacheEntry
{
    public string ContentHash { get; set; } = string.Empty;
    public string SourcePath { get; set; } = string.Empty;
    public bool Label { get; set; }
    public string FeatureFileName { get; set; } = string.Empty;
    public long FileSize { get; set; }
    public long LastWriteUtcTicks { get; set; }
    public int FeatureCount { get; set; }
}
