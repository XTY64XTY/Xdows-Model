using Microsoft.ML;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Maker;

internal class Program
{
    private static void Main(string[] args)
    {
        // 必须在任何 Console 输出之前切换为 UTF-8，否则缓存的 TextWriter 会用旧代码页编码，
        // 导致 █ / ░ 等块字符变成乱码；输出被重定向时同样要切换，否则 936 代码页下 ✓ ✗ ▶ 会变成 ?。
        try
        {
            Console.OutputEncoding = System.Text.Encoding.UTF8;
        }
        catch
        {
            // 无法切换编码时按原有代码页输出。
        }

        // --train-all [featureCacheFolder] [--no-copy]：全量；--train <flash|pro> [featureCacheFolder] [--no-copy]：单模型。
        if (args.Length > 0 &&
            (args[0].Equals("--train-all", StringComparison.OrdinalIgnoreCase) ||
             args[0].Equals("--train", StringComparison.OrdinalIgnoreCase)))
        {
            RunNonInteractiveTraining(args);
            return;
        }

        if (Console.IsInputRedirected)
        {
            Console.WriteLine(NonInteractiveUsage);
            return;
        }

        var config = new TrainingConfig();
        var menu = new TrainingMenu(config);
        while (true)
        {
            switch (menu.ReadAction())
            {
                case TrainingMenu.Item.Train:
                    ExecuteTraining(config, menu.TrainFlash, menu.TrainPro);
                    return;
                case TrainingMenu.Item.Clean:
                    ExecuteCleaning(config, menu.CheckPro);
                    Console.WriteLine("\n按任意键退出...");
                    Console.ReadKey(intercept: true);
                    return;
                case TrainingMenu.Item.Copy:
                    TrainingOutputCopier.CopyToInvokerSource();
                    Console.WriteLine("\n按任意键返回菜单...");
                    Console.ReadKey(intercept: true);
                    break;
                case TrainingMenu.Item.Exit:
                    return;
            }
        }
    }

    private const string NonInteractiveUsage =
        "用法: Xdows-Model-Maker --train <flash|pro> [featureCacheFolder] [--no-copy]\n" +
        "      Xdows-Model-Maker --train-all [featureCacheFolder] [--no-copy]";

    /// <summary>非交互训练的解析结果。<see cref="Models"/> 里的名字与菜单项一致（Flash / Pro）。</summary>
    internal sealed record NonInteractiveTrainingRequest(
        IReadOnlyList<string> Models,
        string? FeatureCacheFolder,
        bool NoCopy);

    private static void RunNonInteractiveTraining(string[] args)
    {
        NonInteractiveTrainingRequest? request = ParseNonInteractiveArguments(args, out string? argumentError);
        if (request == null)
        {
            Console.WriteLine($"参数错误：{argumentError}");
            Console.WriteLine(NonInteractiveUsage);
            Environment.ExitCode = 1;
            return;
        }

        var config = new TrainingConfig();
        if (request.FeatureCacheFolder != null)
            config.FeatureCacheFolder = request.FeatureCacheFolder;

        // 训练失败或中途中断时不复制产物：否则会把过期/截断的模型覆盖进受版本管理的 Models 目录。
        if (!ExecuteTraining(config, request.Models.Contains("Flash"), request.Models.Contains("Pro"),
                DescribeNonInteractiveRequest(request, config)))
        {
            Environment.ExitCode = 1;
            Console.WriteLine("训练未全部成功，已跳过产物复制。");
            return;
        }

        // --no-copy：只训练并把产物留在训练输出目录，由调用方决定何时复制到受版本管理的 Models 目录。
        if (request.NoCopy)
            Console.WriteLine("已按 --no-copy 跳过产物复制。");
        else
            TrainingOutputCopier.CopyToInvokerSource();

        string scope = request.Models.Count > 1 ? "全量" : request.Models[0] + " ";
        Console.WriteLine($"{scope}训练{(request.NoCopy ? string.Empty : "与产物复制")}流程结束。");
    }

    /// <summary>
    /// 解析 --train-all [featureCacheFolder] [--no-copy] 与 --train &lt;flash|pro&gt; [featureCacheFolder] [--no-copy]。
    /// 模型名未知、参数无法识别或特征缓存目录多于一个时返回 null，并在 <paramref name="error"/> 里给出原因。
    /// </summary>
    internal static NonInteractiveTrainingRequest? ParseNonInteractiveArguments(string[] args, out string? error)
    {
        error = null;
        bool trainAll = args.Length > 0 && args[0].Equals("--train-all", StringComparison.OrdinalIgnoreCase);

        string[] models;
        if (trainAll)
        {
            models = ["Flash", "Pro"];
        }
        else
        {
            string? name = args.Length > 1 ? args[1] : null;
            models = name?.ToLowerInvariant() switch
            {
                "flash" => ["Flash"],
                "pro" => ["Pro"],
                _ => []
            };
            if (models.Length == 0)
            {
                error = name == null ? "缺少模型名称。" : $"未知的模型名称: {name}";
                return null;
            }
        }

        string? featureCacheFolder = null;
        bool noCopy = false;
        for (int index = trainAll ? 1 : 2; index < args.Length; index++)
        {
            string argument = args[index];
            if (argument.Equals("--no-copy", StringComparison.OrdinalIgnoreCase))
                noCopy = true;
            else if (argument.StartsWith("--", StringComparison.Ordinal) || featureCacheFolder != null)
            {
                error = $"无法识别的参数: {argument}";
                return null;
            }
            else
                featureCacheFolder = argument;
        }

        return new NonInteractiveTrainingRequest(models, featureCacheFolder, noCopy);
    }

    /// <summary>识别到的模式与参数：写进会话日志，便于事后核对这次训练是怎么触发的。</summary>
    private static string DescribeNonInteractiveRequest(NonInteractiveTrainingRequest request, TrainingConfig config)
    {
        string mode = request.Models.Count > 1 ? "--train-all" : "--train";
        return $"非交互训练: {mode}（{string.Join(" + ", request.Models)}），" +
               $"特征缓存目录: {config.FeatureCacheFolder}，参数: {(request.NoCopy ? "--no-copy" : "无")}";
    }

    private static bool ExecuteTraining(TrainingConfig config, bool trainFlash, bool trainPro, string? commandLine = null)
    {
        if (!trainFlash && !trainPro)
        {
            Console.WriteLine("\n请至少选择一个模型进行训练！");
            return false;
        }

        // 特征统一由 ModelTrainer 按模型类型从持久化缓存加载/提取，数据加载阶段只建立样本清单。
        DataLoadMode mode = DataLoadMode.ProMetadataOnly;

        var selectedModels = new List<string>();
        if (trainFlash) selectedModels.Add("Flash");
        if (trainPro) selectedModels.Add("Pro");

            try
            {
                TrainingUi.BeginSession();
                TrainingUi.SessionHeader(selectedModels.ToArray(), config);
                // 非交互模式把识别到的模式与参数写进会话日志；交互菜单没有命令行，不输出。
                if (commandLine != null)
                    Console.WriteLine(commandLine);

                var data = DataLoader.LoadData(config, mode);
                TrainingUi.LoadingCompleted(data.Count(file => file.Label), data.Count(file => !file.Label));

                if (!ValidateData(data))
                    return false;

                var trainer = new ModelTrainer(config);
                // train-all（同时训练 Pro 与 Flash）：只构建一次 Pro 特征缓存，
                // Flash 从 Pro 混合特征对应的切片派生，避免整份数据集重复提取。
                if (trainPro && trainFlash)
                    trainer.EnableSharedProFeatureSource();
                var testSamples = SelectPredictionSamples(data);
                var outcomes = new List<TrainingModelOutcome>();
                var totalStopwatch = System.Diagnostics.Stopwatch.StartNew();
                int stage = 0;
                int stageCount = selectedModels.Count;

                // 单个模型失败只结束该阶段（标记失败、记录结果），不中断其余模型。
                if (trainFlash)
                {
                    stage++;
                    var stageStopwatch = System.Diagnostics.Stopwatch.StartNew();
                    TrainingUi.Stage("Flash", "训练 Flash 模型", stage, stageCount);
                    ITransformer? flashModel = null;
                    string? failure = null;
                    try
                    {
                        config.PrintFlashConfig();
                        flashModel = trainer.TrainFlashModel(data);
                        if (flashModel == null)
                            TrainingUi.Error("Flash 模型训练失败，跳过预测测试。");
                        else
                        {
                            TrainingUi.Info("对部分样本进行 Flash 预测测试:");
                            WritePredictionPairs(testSamples, sample => trainer.PredictFlash(flashModel, sample));
                        }
                    }
                    catch (Exception ex)
                    {
                        failure = ex.Message;
                        Console.WriteLine($"堆栈跟踪: {ex.StackTrace}");
                    }

                    stageStopwatch.Stop();
                    TrainingUi.StageEnd("Flash", flashModel != null, stageStopwatch.Elapsed, failure);
                    outcomes.Add(new TrainingModelOutcome(
                        "Flash", flashModel != null, stageStopwatch.Elapsed, config.FlashModelPath, config.FlashOnnxPath, trainer.LastTrainingMetrics));
                    if (flashModel != null)
                    {
                        TrainingUi.Success($"ML.NET 模型已保存至: {config.FlashModelPath}");
                        TrainingUi.Success($"ONNX 模型已保存至: {config.FlashOnnxPath}");
                    }
                }

                if (trainPro)
                {
                    stage++;
                    var stageStopwatch = System.Diagnostics.Stopwatch.StartNew();
                    TrainingUi.Stage("Pro", "训练 Pro 混合特征模型", stage, stageCount);
                    ITransformer? proModel = null;
                    string? failure = null;
                    try
                    {
                        config.PrintProConfig();

                        proModel = trainer.TrainProModel(data);

                        if (proModel == null)
                        {
                            TrainingUi.Error("Pro 模型训练失败，跳过预测测试。");
                        }
                        else
                        {
                            TrainingUi.Info("对部分样本进行 Pro 预测测试:");
                            WritePredictionPairs(testSamples, sample => trainer.PredictPro(proModel, sample));
                        }
                    }
                    catch (Exception ex)
                    {
                        failure = ex.Message;
                        Console.WriteLine($"堆栈跟踪: {ex.StackTrace}");
                    }

                    stageStopwatch.Stop();
                    TrainingUi.StageEnd("Pro", proModel != null, stageStopwatch.Elapsed, failure);
                    if (proModel != null)
                    {
                        TrainingUi.Success($"ML.NET 模型已保存至: {config.ProModelPath}");
                        TrainingUi.Success($"ONNX 模型已保存至: {config.ProOnnxPath}");
                        TrainingUi.Success($"特征维度: {ProHybridFileFeatures.FeatureCount}");
                    }
                    outcomes.Add(new TrainingModelOutcome(
                        "Pro", proModel != null, stageStopwatch.Elapsed, config.ProModelPath, config.ProOnnxPath, trainer.LastTrainingMetrics));
                }

                totalStopwatch.Stop();
                TrainingUi.Summary(outcomes, totalStopwatch.Elapsed, data.Count);
                // 所有选中模型都成功才算训练成功：任一模型失败时产物可能缺失或过期。
                return outcomes.Count == selectedModels.Count && outcomes.All(outcome => outcome.Succeeded);
            }
        catch (Exception ex)
        {
            TrainingUi.Error($"发生错误: {ex.Message}");
            Console.WriteLine($"堆栈跟踪: {ex.StackTrace}");
            return false;
        }
        finally
        {
            TrainingUi.EndSession(commandLine == null ? "训练结束，按任意键退出..." : null);
        }
    }

    private static List<FileData> SelectPredictionSamples(IReadOnlyList<FileData> data)
    {
        return data.Where(file => file.Label).Take(2)
            .Concat(data.Where(file => !file.Label).Take(2))
            .ToList();
    }

    private static void WritePredictionPairs(IReadOnlyList<FileData> samples, Func<FileData, string> predict)
    {
        for (int index = 0; index < samples.Count; index += 2)
            Console.WriteLine(string.Join("  |  ", samples.Skip(index).Take(2).Select(predict)));
    }

    private static void ExecuteCleaning(TrainingConfig config, bool proCheck)
    {
        try
        {
            if (proCheck)
            {
                DataLoader.CleanNonPEFiles(config, proCheck: true);
            }
            else
            {
                DataLoader.CleanNonPEFiles(config);
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\n发生错误: {ex.Message}");
            Console.WriteLine($"堆栈跟踪: {ex.StackTrace}");
        }
    }

    private static bool ValidateData(List<FileData> data)
    {
        if (data.Count == 0)
        {
            Console.WriteLine("没有加载到任何数据，请检查文件目录是否正确。");
            return false;
        }

        var blackCount = data.Count(d => d.Label);
        var whiteCount = data.Count(d => !d.Label);
        Console.WriteLine($"\n数据统计：总数 {data.Count}，黑 {blackCount}，白 {whiteCount}");

        if (blackCount == 0 || whiteCount == 0)
        {
            Console.WriteLine("需要同时有黑文件和白文件才能训练模型！");
            return false;
        }

        return true;
    }
}
