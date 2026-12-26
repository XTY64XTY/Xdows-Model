using System.Text.RegularExpressions;
using Microsoft.ML;
using Xdows_Model_Config;
using Xdows_Model_Invoker;
using Xdows_Model_Maker;
using NonInteractiveTrainingRequest = Xdows_Model_Maker.Program.NonInteractiveTrainingRequest;

namespace Xdows_Model_ArchitectureTests;

/// <summary>
/// 单模型非交互训练入口（--train / --no-copy）、Flash 提取失败样本剔除（A4）
/// 与 Flash 确定性保留测试集切分的回归测试。
/// </summary>
internal static class SingleModelTrainingTests
{
    public static void Run(string blackPeSamplePath, string whitePeSamplePath)
    {
        AssertNonInteractiveArguments();
        AssertFlashHoldoutSplit();
        AssertFlashCalibration();
        AssertFailedFlashFeaturesAreSkipped(blackPeSamplePath, whitePeSamplePath);
        Console.WriteLine("PASS: 非交互训练参数解析正确；Flash 保留测试集切分确定、可增长且按类别分层；提取失败的 Flash 样本被剔除而不是变成全零行。");
    }

    private static void AssertNonInteractiveArguments()
    {
        // --train-all 训练两个模型、默认特征缓存目录、训练成功后复制产物。
        NonInteractiveTrainingRequest all = Accept("--train-all");
        if (!all.Models.SequenceEqual(["Flash", "Pro"]) ||
            all.FeatureCacheFolder != null ||
            all.NoCopy)
        {
            throw new InvalidOperationException("--train-all 的默认解析结果应为 Flash 与 Pro。");
        }

        NonInteractiveTrainingRequest allWithCache = Accept("--train-all", @"D:\Code\Model\Files\Feature");
        if (allWithCache.FeatureCacheFolder != @"D:\Code\Model\Files\Feature" || allWithCache.NoCopy)
            throw new InvalidOperationException("--train-all 的特征缓存目录没有被采用。");

        // --no-copy 位置任意、大小写不敏感。
        string[][] noCopyArgumentSets =
        [
            ["--train-all", @"D:\cache", "--no-copy"],
            ["--TRAIN-ALL", "--NO-COPY", @"D:\cache"]
        ];
        foreach (string[] args in noCopyArgumentSets)
        {
            NonInteractiveTrainingRequest request = Accept(args);
            if (!request.NoCopy || request.FeatureCacheFolder != @"D:\cache" || request.Models.Count != 2)
                throw new InvalidOperationException($"--train-all 没有识别出 --no-copy：[{string.Join(" ", args)}]。");
        }

        // --train <model>：只训练指定模型；模型名大小写不敏感。
        foreach (var (name, expected) in new[] { ("flash", "Flash"), ("PRO", "Pro") })
        {
            NonInteractiveTrainingRequest single = Accept("--train", name, @"D:\cache", "--no-copy");
            if (!single.Models.SequenceEqual([expected]) || single.FeatureCacheFolder != @"D:\cache" || !single.NoCopy)
                throw new InvalidOperationException($"--train {name} 的解析结果错误。");
        }

        NonInteractiveTrainingRequest flashDefault = Accept("--train", "flash");
        if (!flashDefault.Models.SequenceEqual(["Flash"]) || flashDefault.FeatureCacheFolder != null || flashDefault.NoCopy)
            throw new InvalidOperationException("--train flash 不带可选参数时应使用默认特征缓存目录并复制产物。");

        Reject("未知的模型名称", "--train", "standard");
        Reject("未知的模型名称", "--train", "turbo");
        Reject("缺少模型名称", "--train");
        Reject("无法识别的参数", "--train-all", "--nocoopy");
        Reject("无法识别的参数", "--train", "flash", @"D:\a", @"D:\b");
    }

    private static NonInteractiveTrainingRequest Accept(params string[] args)
    {
        NonInteractiveTrainingRequest? request = Xdows_Model_Maker.Program.ParseNonInteractiveArguments(args, out string? error);
        if (request == null)
            throw new InvalidOperationException($"参数 [{string.Join(" ", args)}] 应被接受，实际报错：{error}。");
        return request;
    }

    private static void Reject(string expectedFragment, params string[] args)
    {
        NonInteractiveTrainingRequest? request = Xdows_Model_Maker.Program.ParseNonInteractiveArguments(args, out string? error);
        if (request != null || string.IsNullOrEmpty(error) || !error.Contains(expectedFragment))
        {
            throw new InvalidOperationException(
                $"参数 [{string.Join(" ", args)}] 应报“{expectedFragment}”，实际：{(request == null ? error : "被接受")}。");
        }
    }

    private static void AssertFlashHoldoutSplit()
    {
        string root = Path.Combine(Path.GetTempPath(), $"xdows-flash-holdout-{Guid.NewGuid():N}");
        string blackRoot = Path.Combine(root, "Black");
        string whiteRoot = Path.Combine(root, "White");
        const int perClass = 20_000;

        var files = new List<FileData>(perClass * 2);
        for (int index = 0; index < perClass; index++)
        {
            files.Add(new FileData { FilePath = Path.Combine(blackRoot, $"sample-{index:D6}.exe"), Label = true });
            files.Add(new FileData { FilePath = Path.Combine(whiteRoot, $"sample-{index:D6}.dll"), Label = false });
        }

        FlashHoldoutSplitResult split = FlashHoldoutSplit.Partition(files, blackRoot, whiteRoot);
        if (split.TrainIndices.Count + split.TestIndices.Count != files.Count ||
            split.TrainBlackCount + split.TestBlackCount != perClass ||
            split.TrainWhiteCount + split.TestWhiteCount != perClass)
        {
            throw new InvalidOperationException("Flash 切分的计数与样本总数不一致。");
        }
        if (split.TestIndices.Count(index => files[index].Label) != split.TestBlackCount ||
            split.TrainIndices.Count(index => files[index].Label) != split.TrainBlackCount)
            throw new InvalidOperationException("Flash 切分的类别计数与实际归属不一致。");

        // 两个类别按同一比例分层：键均匀分布，允许少量抽样波动。
        foreach ((string name, int held) in new[] { ("黑", split.TestBlackCount), ("白", split.TestWhiteCount) })
        {
            double fraction = (double)held / perClass;
            if (Math.Abs(fraction - FlashHoldoutSplit.TestFraction) > 0.01)
                throw new InvalidOperationException($"Flash 保留测试集{name}样本比例为 {fraction:P2}，偏离 {FlashHoldoutSplit.TestFraction:P0}。");
        }

        // 行序打乱：每个文件的归属不变。
        var random = new Random(20261220);
        List<FileData> shuffled = files.OrderBy(_ => random.Next()).ToList();
        FlashHoldoutSplitResult shuffledSplit = FlashHoldoutSplit.Partition(shuffled, blackRoot, whiteRoot);
        if (!SideKeys(files, split, true).SetEquals(SideKeys(shuffled, shuffledSplit, true)) ||
            !SideKeys(files, split, false).SetEquals(SideKeys(shuffled, shuffledSplit, false)))
        {
            throw new InvalidOperationException("行序变化后 Flash 保留测试集的归属发生了变化。");
        }

        // 数据集增长：旧保留样本仍是保留样本，旧训练样本不会被改划进保留测试集。
        const int addedPerClass = 5_000;
        var grown = new List<FileData>(files);
        for (int index = perClass; index < perClass + addedPerClass; index++)
        {
            grown.Add(new FileData { FilePath = Path.Combine(blackRoot, $"sample-{index:D6}.exe"), Label = true });
            grown.Add(new FileData { FilePath = Path.Combine(whiteRoot, $"sample-{index:D6}.dll"), Label = false });
        }
        HashSet<string> grownHoldout = SideKeys(grown, FlashHoldoutSplit.Partition(grown, blackRoot, whiteRoot), true);
        if (!SideKeys(files, split, true).IsSubsetOf(grownHoldout))
            throw new InvalidOperationException("数据集增长后，原有的保留测试集样本被改划进了训练集。");
        if (SideKeys(files, split, false).Overlaps(grownHoldout))
            throw new InvalidOperationException("数据集增长后，原有的训练样本被改划进了保留测试集。");

        // 类别根目录搬家：键只取相对路径，归属不变。
        string relocatedRoot = Path.Combine(Path.GetTempPath(), $"xdows-flash-holdout-moved-{Guid.NewGuid():N}");
        var relocated = new List<FileData>(files.Count);
        foreach (FileData file in files)
        {
            relocated.Add(new FileData
            {
                FilePath = Path.Combine(relocatedRoot, file.Label ? "Black" : "White", Path.GetFileName(file.FilePath)),
                Label = file.Label
            });
        }
        FlashHoldoutSplitResult relocatedSplit = FlashHoldoutSplit.Partition(
            relocated,
            Path.Combine(relocatedRoot, "Black"),
            Path.Combine(relocatedRoot, "White"));
        if (!SideKeys(files, split, true).SetEquals(SideKeys(relocated, relocatedSplit, true)))
            throw new InvalidOperationException("类别根目录变化后 Flash 保留测试集的归属发生了变化。");

        // 清单落盘：产物目录的 holdout 子目录，按路径排序；行序不同的输入写出完全相同的字节。
        string outputDirectory = Path.Combine(root, "out");
        string expectedPath = Path.Combine(outputDirectory, "holdout", "Xdows-Model-Flash.holdout.txt");
        string listPath = FlashHoldoutSplit.SaveHoldoutList(
            outputDirectory, "Xdows-Model-Flash", split.TestIndices.Select(index => files[index].FilePath));
        if (listPath != expectedPath)
            throw new InvalidOperationException($"保留测试集清单路径错误：{listPath}。");
        byte[] firstBytes = File.ReadAllBytes(listPath);
        FlashHoldoutSplit.SaveHoldoutList(
            outputDirectory, "Xdows-Model-Flash", shuffledSplit.TestIndices.Select(index => shuffled[index].FilePath));
        if (!firstBytes.SequenceEqual(File.ReadAllBytes(listPath)))
            throw new InvalidOperationException("行序不同时写出的保留测试集清单字节不一致。");

        string[] lines = File.ReadAllLines(listPath);
        if (lines.Length != split.TestIndices.Count ||
            !lines.SequenceEqual(lines.OrderBy(line => line, StringComparer.OrdinalIgnoreCase)) ||
            !lines.Select(Path.GetFullPath).ToHashSet(StringComparer.OrdinalIgnoreCase)
                .SetEquals(split.TestIndices.Select(index => Path.GetFullPath(files[index].FilePath))))
        {
            throw new InvalidOperationException("保留测试集清单没有按路径排序或与切分结果不一致。");
        }

        // 产物复制只按文件名在输出目录顶层查找：holdout 子目录既不会被复制，也挡不住模型文件。
        string[] copiedNames = TrainingOutputCopier.EnumerateOnnxFileNames().ToArray();
        if (copiedNames.Length == 0 || copiedNames.Any(name => name != Path.GetFileName(name)))
            throw new InvalidOperationException("产物复制清单里出现了带目录的路径，holdout 子目录可能影响复制。");
    }

    private static HashSet<string> SideKeys(IReadOnlyList<FileData> files, FlashHoldoutSplitResult split, bool holdout)
    {
        var keys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (int index in holdout ? split.TestIndices : split.TrainIndices)
        {
            FileData file = files[index];
            keys.Add((file.Label ? "B:" : "W:") + Path.GetFileName(file.FilePath));
        }
        return keys;
    }

    private static void AssertFlashCalibration()
    {
        string root = Path.Combine(Path.GetTempPath(), "xdows-flash-split");
        var config = new TrainingConfig { BlackFolder = root, WhiteFolder = root, FlashTargetFalsePositiveRate = 0.25 };
        var files = Enumerable.Range(0, 200).Select(i => new FileData
        {
            FilePath = Path.Combine(root, $"sample-{i}.exe"), Label = i % 2 == 0
        }).ToList();
        var rows = files.Select((file, i) => new FlashBinaryTrainingData { Features = [i], Label = file.Label }).ToList();
        var split = FlashHoldoutSplit.Partition(files, root, root);
        var original = FlashPeCalibration.Split(split, rows, files, config);
        int test = split.TestIndices[0], calibration = original.Calibration[0];
        rows[original.Fit[0]].Features = [.. rows[test].Features];
        rows[original.Fit[1]].Features = [.. rows[calibration].Features];
        rows[original.Calibration[1]].Features = [.. rows[test].Features];
        var actual = FlashPeCalibration.Split(split, rows, files, config);
        if (actual.Excluded != 3 || !actual.Fit.SequenceEqual(original.Fit.Skip(2)) ||
            !actual.Calibration.SequenceEqual(original.Calibration.Where(i => i != original.Calibration[1])))
            throw new InvalidOperationException("Flash 同特征向量跨集去重没有遵守测试、校准、拟合的优先级。");

        ThresholdEvaluationRow[] scores =
        [
            new() { Label = false, Probability = 0.1f }, new() { Label = false, Probability = 0.2f },
            new() { Label = false, Probability = 0.75f }, new() { Label = false, Probability = 0.75f },
            new() { Label = true, Probability = 0.75f }, new() { Label = true, Probability = 0.875f }
        ];
        config.FalsePositiveCostRatio = 0.1; // 无约束的最小代价会选 75%，但同分白样本不能拆开。
        if (FlashPeCalibration.SelectThreshold(scores, config) != 87.5)
            throw new InvalidOperationException("Flash 校准未正确处理 FPR 上限处的同分组。");
        config.FlashThreshold = 70;
        if (FlashPeCalibration.SelectThreshold(scores, config) != config.FlashThreshold)
            throw new InvalidOperationException("无法满足误报预算时，推荐阈值必须退回固定阈值。");
    }

    private static void AssertFailedFlashFeaturesAreSkipped(string blackPeSamplePath, string whitePeSamplePath)
    {
        if (TrainingUi.IsSessionActive)
            throw new InvalidOperationException("TrainingUi 会话仍在活动，无法进行 Flash 端到端训练检查。");

        string root = Path.Combine(Path.GetTempPath(), $"xdows-flash-training-{Guid.NewGuid():N}");
        string blackFolder = Path.Combine(root, "Black");
        string whiteFolder = Path.Combine(root, "White");
        string outputDirectory = Path.Combine(root, "out");
        Directory.CreateDirectory(blackFolder);
        Directory.CreateDirectory(whiteFolder);
        try
        {
            // 每份样本用不同的文件长度，避免整组副本因与外层测试集重复而被排除。
            static void WriteFixture(string source, string destination, int index)
            {
                using var input = File.OpenRead(source);
                using var output = File.Create(destination);
                input.CopyTo(output);
                output.SetLength(input.Length + (index + 1) * 64);
            }

            const int validPerClass = 30;
            for (int index = 0; index < validPerClass; index++)
            {
                WriteFixture(blackPeSamplePath, Path.Combine(blackFolder, $"black-{index:D3}.dll"), index);
                WriteFixture(whitePeSamplePath, Path.Combine(whiteFolder, $"white-{index:D3}.exe"), index);
            }

            // 非 PE 文件：Flash 特征提取会抛异常。训练数据按 ProMetadataOnly 加载，FlashFeatures 保持默认值（128 个 0）。
            File.WriteAllText(Path.Combine(blackFolder, "broken-black.txt"), new string('x', 256));
            File.WriteAllText(Path.Combine(whiteFolder, "broken-white.txt"), new string('x', 256));

            var config = new TrainingConfig
            {
                BlackFolder = blackFolder,
                WhiteFolder = whiteFolder,
                FeatureCacheFolder = Path.Combine(root, "Feature"),
                FlashModelPath = Path.Combine(outputDirectory, "Xdows-Model-Flash.zip"),
                FlashOnnxPath = Path.Combine(outputDirectory, "Xdows-Model-Flash.onnx"),
                FlashNumberOfIterations = 10
            };
            List<FileData> data = DataLoader.LoadData(blackFolder, whiteFolder, mode: DataLoadMode.ProMetadataOnly);

            // 第一次：62 个文件全部新提取、2 个失败；有效样本 60 个——失败的按类别计数后剔除，而不是变成全零行。
            string firstRun = CaptureConsole(() => new ModelTrainer(config).TrainFlashModel(data));
            AssertContains(firstRun, "新提取 60，失败 2");
            AssertContains(firstRun, "有效训练数据：60 个");
            AssertContains(firstRun, "警告：2 个文件特征为空（提取失败或缺失），已跳过（黑 1，白 1）");

            Match splitLine = Regex.Match(
                firstRun,
                @"Flash 分层切分：训练 (\d+)（黑 (\d+)，白 (\d+)），测试 (\d+)（黑 (\d+)，白 (\d+)）");
            if (!splitLine.Success)
                throw new InvalidOperationException($"训练输出里没有 Flash 切分行：{Tail(firstRun)}");

            string holdoutPath = Path.Combine(outputDirectory, "holdout", "Xdows-Model-Flash.holdout.txt");
            AssertContains(firstRun, $"Flash 保留测试集清单已保存至: {holdoutPath}");
            byte[] firstHoldout = File.ReadAllBytes(holdoutPath);
            string[] holdoutLines = File.ReadAllLines(holdoutPath);
            if (holdoutLines.Length != int.Parse(splitLine.Groups[4].Value) ||
                holdoutLines.Count(line => IsUnder(line, blackFolder)) != int.Parse(splitLine.Groups[5].Value) ||
                holdoutLines.Count(line => IsUnder(line, whiteFolder)) != int.Parse(splitLine.Groups[6].Value))
            {
                throw new InvalidOperationException($"保留测试集清单与切分行的计数不一致：{Tail(firstRun)}");
            }
            if (holdoutLines.Any(line => line.EndsWith(".txt", StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException("提取失败的文件出现在了保留测试集清单里。");

            // 第二次：特征缓存命中；同一会话、同一 MLContext 里先在另一批数据上训练过 Flash
            // （旧实现的随机切分会因此改变随机状态），保留测试集与评估指标仍必须与第一次完全一致。
            string warmupDirectory = Path.Combine(root, "warmup");
            Directory.CreateDirectory(warmupDirectory);
            string secondRun = CaptureConsole(() =>
            {
                var trainer = new ModelTrainer(config);
                trainer.TrainFlashModel(data.Take(56).ToList(), Path.Combine(warmupDirectory, "Xdows-Model-Flash.zip"));
                return trainer.TrainFlashModel(data);
            });
            AssertContains(secondRun, "复用 60，新提取 0，失败 2");
            AssertContains(secondRun, "有效训练数据：60 个");
            if (!firstHoldout.SequenceEqual(File.ReadAllBytes(holdoutPath)))
                throw new InvalidOperationException("第二次训练写出的保留测试集清单与第一次不一致。");

            string firstMetrics = EvaluationBlock(firstRun);
            if (firstMetrics.Length == 0 || firstMetrics != EvaluationBlock(secondRun))
                throw new InvalidOperationException("预热后重新训练 Flash 时，评估指标与第一次不一致。");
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

    /// <summary>截获 <paramref name="action"/> 期间的 Console 输出（训练器的日志都走 Console.WriteLine）。</summary>
    private static string CaptureConsole(Func<ITransformer?> action)
    {
        TextWriter originalOut = Console.Out;
        var captured = new StringWriter();
        Console.SetOut(captured);
        try
        {
            if (action() == null)
                throw new InvalidOperationException($"训练没有产出模型：{Tail(captured.ToString())}");
            return captured.ToString();
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }

    /// <summary>取最后一段“=== 模型评估结果 ===”到“正在保存”之间的输出，里面只有指标、没有耗时。</summary>
    private static string EvaluationBlock(string output)
    {
        int start = output.LastIndexOf("=== 模型评估结果 ===", StringComparison.Ordinal);
        if (start < 0)
            return string.Empty;
        int end = output.IndexOf("正在保存", start, StringComparison.Ordinal);
        return (end < 0 ? output[start..] : output[start..end]).Replace("\r", string.Empty);
    }

    private static void AssertContains(string output, string expected)
    {
        if (!output.Contains(expected, StringComparison.Ordinal))
            throw new InvalidOperationException($"训练输出缺少“{expected}”：{Tail(output)}");
    }

    private static string Tail(string output)
    {
        string[] lines = output.Replace("\r", string.Empty).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        return string.Join(" | ", lines.TakeLast(12));
    }

    private static bool IsUnder(string path, string directory)
    {
        string root = Path.GetFullPath(directory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        return Path.GetFullPath(path).StartsWith(root, StringComparison.OrdinalIgnoreCase);
    }
}
