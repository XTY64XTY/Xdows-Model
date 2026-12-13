using Xdows_Model_Config;
using Xdows_Model_Invoker;
using Xdows_Model_Maker;

namespace Xdows_Model_ArchitectureTests;

internal static class FeatureCacheStoreArchitectureTests
{
    public static void Run(string blackPeSamplePath, string whitePeSamplePath)
    {
        string root = Path.Combine(Path.GetTempPath(), $"xdows-feature-cache-{Guid.NewGuid():N}");
        string blackDirectory = Path.Combine(root, "Black");
        string whiteDirectory = Path.Combine(root, "White");
        string cacheDirectory = Path.Combine(root, "Feature");
        Directory.CreateDirectory(blackDirectory);
        Directory.CreateDirectory(whiteDirectory);

        try
        {
            string blackPath = Path.Combine(blackDirectory, "black.bin");
            string whitePath = Path.Combine(whiteDirectory, "white.bin");
            File.Copy(blackPeSamplePath, blackPath);
            File.Copy(whitePeSamplePath, whitePath);

            var store = new ProFeatureCacheStore(cacheDirectory);
            FeatureExtractionSummary full = store.Extract(FeatureExtractionMode.Full, blackDirectory, whiteDirectory);
            if (full.ExtractedCount != 2 || full.ReusedCount != 0 || full.FailedCount != 0)
                throw new InvalidOperationException(
                    $"全量特征提取结果错误：提取 {full.ExtractedCount}，复用 {full.ReusedCount}，失败 {full.FailedCount}。");

            FeatureCacheManifest? manifest = store.LoadManifest();
            if (manifest == null || manifest.Entries.Count != 2)
                throw new InvalidOperationException("全量特征提取没有生成完整的缓存清单。");
            store.EnsureCompatible(manifest);

            var trainingFiles = new List<FileData>
            {
                new() { FilePath = blackPath, Label = true },
                new() { FilePath = whitePath, Label = false }
            };
            IReadOnlyList<ProFeatureCacheEntry> trainingEntries = store.LoadForTraining(
                trainingFiles,
                out int extractedForTraining,
                out int reusedForTraining);
            if (extractedForTraining != 0 || reusedForTraining != 2 || trainingEntries.Count != 2)
                throw new InvalidOperationException(
                    $"训练未复用持久化特征：提取 {extractedForTraining}，复用 {reusedForTraining}。");

            FeatureExtractionSummary incremental = store.Extract(FeatureExtractionMode.Incremental, blackDirectory, whiteDirectory);
            if (incremental.ExtractedCount != 0 || incremental.ReusedCount != 2 || incremental.FailedCount != 0)
                throw new InvalidOperationException(
                    $"增量特征提取没有复用未变化样本：提取 {incremental.ExtractedCount}，复用 {incremental.ReusedCount}。");

            string addedPath = Path.Combine(blackDirectory, "added.bin");
            File.Copy(whitePeSamplePath, addedPath);
            File.Delete(blackPath);
            FeatureExtractionSummary changed = store.Extract(FeatureExtractionMode.Incremental, blackDirectory, whiteDirectory);
            if (changed.ExtractedCount != 0 || changed.ReusedCount != 2 || changed.RemovedCount != 1)
                throw new InvalidOperationException(
                    $"增量特征提取未正确处理新增/删除：提取 {changed.ExtractedCount}，复用 {changed.ReusedCount}，移除 {changed.RemovedCount}。");

            manifest = store.LoadManifest();
            if (manifest == null)
                throw new InvalidOperationException("增量特征提取后缓存清单丢失。");
            manifest.FeatureCount++;
            File.WriteAllText(
                Path.Combine(cacheDirectory, "features.manifest.json"),
                System.Text.Json.JsonSerializer.Serialize(manifest));

            bool mismatchRejected = false;
            try
            {
                store.Extract(FeatureExtractionMode.Incremental, blackDirectory, whiteDirectory);
            }
            catch (FeatureCacheCompatibilityException)
            {
                mismatchRejected = true;
            }
            if (!mismatchRejected)
                throw new InvalidOperationException("增量特征提取没有拒绝与当前训练特征不匹配的缓存。");

            Console.WriteLine("PASS: 持久化特征缓存支持全量、增量差异处理，并拒绝特征布局不匹配的增量缓存。");
        }
        finally
        {
            try
            {
                Directory.Delete(root, recursive: true);
            }
            catch (IOException)
            {
                // 临时目录清理失败不影响断言结论。
            }
        }
    }
}
