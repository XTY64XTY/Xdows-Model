using Microsoft.ML;
using Xdows_Model_Config;
using Xdows_Model_Invoker;

namespace Xdows_Model_Maker;

internal class Program
{
    private enum MenuItemType
    {
        Header,
        Checkbox,
        Action
    }

    private class MenuItem
    {
        public string Text { get; set; } = "";
        public MenuItemType Type { get; set; }
        public bool IsChecked { get; set; }
        public Action? Action { get; set; }
        public Func<bool>? IsEnabled { get; set; }
    }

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

        // --train-all [featureCacheFolder] [--no-copy]：全量；--train <flash|standard|pro> [featureCacheFolder] [--no-copy]：单模型。
        if (args.Length > 0 &&
            (args[0].Equals("--train-all", StringComparison.OrdinalIgnoreCase) ||
             args[0].Equals("--train", StringComparison.OrdinalIgnoreCase)))
        {
            RunNonInteractiveTraining(args);
            return;
        }

        DrawBanner();

        WriteColored("\n（↑ ↓ 选择，Enter 确定/切换选中状态）\n", ConsoleColor.DarkGray);

        var menuItems = new List<MenuItem>
        {
            new() { Text = "特征训练", Type = MenuItemType.Header },
            new() { Text = "Flash 模型", Type = MenuItemType.Checkbox, IsChecked = false },
            new() { Text = "Standard 模型", Type = MenuItemType.Checkbox, IsChecked = false },
            new() { Text = "Pro 模型", Type = MenuItemType.Checkbox, IsChecked = false },
            new() { Text = "", Type = MenuItemType.Header },
            new() { Text = "开始训练", Type = MenuItemType.Action },
            new() { Text = "", Type = MenuItemType.Header },
            new() { Text = "样本清洗", Type = MenuItemType.Header },
            new() { Text = "含Pro兼容性检查", Type = MenuItemType.Checkbox, IsChecked = false },
            new() { Text = "", Type = MenuItemType.Header },
            new() { Text = "开始清洗", Type = MenuItemType.Action },
            new() { Text = "", Type = MenuItemType.Header },
            new() { Text = "其它选项", Type = MenuItemType.Header },
            new() { Text = "复制产物到调用器", Type = MenuItemType.Action },
            new() { Text = "退出程序", Type = MenuItemType.Action }
        };

        int selectedIndex = 1;
        bool exitMenu = false;

        while (!exitMenu)
        {
            DrawMenu(menuItems, selectedIndex);

            var key = Console.ReadKey(intercept: true);
            switch (key.Key)
            {
                case ConsoleKey.UpArrow:
                    selectedIndex = GetPreviousSelectableIndex(menuItems, selectedIndex);
                    break;
                case ConsoleKey.DownArrow:
                    selectedIndex = GetNextSelectableIndex(menuItems, selectedIndex);
                    break;
                case ConsoleKey.Enter:
                    var item = menuItems[selectedIndex];
                    switch (item.Type)
                    {
                        case MenuItemType.Checkbox:
                            item.IsChecked = !item.IsChecked;
                            break;
                        case MenuItemType.Action:
                            if (item.Text == "开始训练")
                            {
                                var config = new TrainingConfig();
                                ExecuteTraining(config, menuItems);
                                exitMenu = true;
                            }
                            else if (item.Text == "开始清洗")
                            {
                                var config = new TrainingConfig();
                                ExecuteCleaning(config, menuItems);
                                exitMenu = true;
                            }
                            else if (item.Text == "复制产物到调用器")
                            {
                                Console.WriteLine();
                                TrainingOutputCopier.CopyToInvokerSource();
                                Console.WriteLine("\n按任意键返回菜单...");
                                Console.ReadKey();
                            }
                            else if (item.Text == "退出程序")
                            {
                                exitMenu = true;
                            }
                            break;
                    }
                    break;
                case ConsoleKey.Escape:
                    exitMenu = true;
                    break;
            }
        }

        Console.WriteLine("\n按任意键退出...");
        Console.ReadKey();
    }

    private const string NonInteractiveUsage =
        "用法: Xdows-Model-Maker --train <flash|standard|pro> [featureCacheFolder] [--no-copy]\n" +
        "      Xdows-Model-Maker --train-all [featureCacheFolder] [--no-copy]";

    /// <summary>非交互训练的解析结果。<see cref="Models"/> 里的名字与菜单项一致（Flash / Standard / Pro）。</summary>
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

        var menuItems = new List<MenuItem> { new() { Text = "特征训练", Type = MenuItemType.Header } };
        foreach (string model in request.Models)
            menuItems.Add(new() { Text = model + " 模型", Type = MenuItemType.Checkbox, IsChecked = true });

        // 训练失败或中途中断时不复制产物：否则会把过期/截断的模型覆盖进受版本管理的 Models 目录。
        if (!ExecuteTraining(config, menuItems, DescribeNonInteractiveRequest(request, config)))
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
    /// 解析 --train-all [featureCacheFolder] [--no-copy] 与 --train &lt;flash|standard|pro&gt; [featureCacheFolder] [--no-copy]。
    /// 模型名未知、参数无法识别或特征缓存目录多于一个时返回 null，并在 <paramref name="error"/> 里给出原因。
    /// </summary>
    internal static NonInteractiveTrainingRequest? ParseNonInteractiveArguments(string[] args, out string? error)
    {
        error = null;
        bool trainAll = args.Length > 0 && args[0].Equals("--train-all", StringComparison.OrdinalIgnoreCase);

        string[] models;
        if (trainAll)
        {
            models = ["Standard", "Flash", "Pro"];
        }
        else
        {
            string? name = args.Length > 1 ? args[1] : null;
            models = name?.ToLowerInvariant() switch
            {
                "flash" => ["Flash"],
                "standard" => ["Standard"],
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

    private static bool ColorsEnabled => !Console.IsOutputRedirected;

    private static void WriteColored(string text, ConsoleColor color)
    {
        if (!ColorsEnabled)
        {
            Console.WriteLine(text);
            return;
        }

        ConsoleColor previous = Console.ForegroundColor;
        Console.ForegroundColor = color;
        Console.WriteLine(text);
        Console.ForegroundColor = previous;
    }

    private static void WriteMenuLine(string prefix, string text, ConsoleColor color, bool selected)
    {
        if (!ColorsEnabled)
        {
            Console.WriteLine($"{prefix}{text}");
            return;
        }

        ConsoleColor previousForeground = Console.ForegroundColor;
        ConsoleColor previousBackground = Console.BackgroundColor;
        if (selected)
        {
            Console.BackgroundColor = ConsoleColor.DarkCyan;
            Console.ForegroundColor = ConsoleColor.White;
        }
        else
        {
            Console.ForegroundColor = color;
        }

        Console.WriteLine($"{prefix}{text}");
        Console.ForegroundColor = previousForeground;
        Console.BackgroundColor = previousBackground;
    }

    private static void DrawBanner()
    {
        const string border = "================================================================";
        WriteGradientLine(border, 0);
        WriteGradientLine(@" __  __   _                      __  __           _      _ ", 1);
        WriteGradientLine(@" \ \/ /__| | _____      _____   |  \/  | ___   __| | ___| |", 2);
        WriteGradientLine(@"  \  // _` |/ _ \ \ /\ / / __|  | |\/| |/ _ \ / _` |/ _ \ |", 3);
        WriteGradientLine(@"  /  \ (_| | (_) \ V  V /\__ \  | |  | | (_) | (_| |  __/ |", 4);
        WriteGradientLine(@" /_/\_\__,_|\___/ \_/\_/ |___/  |_|  |_|\___/ \__,_|\___|_|", 5);
        WriteColored("\n                                                  —— By Shiyi", ConsoleColor.DarkGray);
        WriteGradientLine(border, 6);
    }

    private static void WriteGradientLine(string text, int lineIndex)
    {
        if (!ColorsEnabled)
        {
            Console.WriteLine(text);
            return;
        }

        Console.WriteLine(TrainingUi.GradientLine(text, lineIndex));
    }

    private static void ClearConsole()
    {
        // 清除整个屏幕缓冲区，包括滚动区域
        Console.Clear();

        // 尝试清除滚动缓冲区（Windows 特定）
        try
        {
            if (OperatingSystem.IsWindows())
            {
                // 使用 ANSI 转义序列清除屏幕和滚动缓冲区
                Console.Write("\x1b[3J");
                Console.Write("\x1b[H");
            }
        }
        catch
        {
            // 如果 ANSI 转义序列不支持，忽略错误
        }
    }

    private static void DrawMenu(List<MenuItem> items, int selectedIndex)
    {
        // 清除整个屏幕缓冲区（包括滚动区域）
        ClearConsole();

        // 重新绘制标题
        DrawBanner();
        WriteColored("\n（↑ ↓ 选择，Enter 确定/切换选中状态）\n", ConsoleColor.DarkGray);

        // 绘制菜单项
        for (int i = 0; i < items.Count; i++)
        {
            var item = items[i];
            bool isSelected = i == selectedIndex;

            if (item.Type == MenuItemType.Header)
            {
                if (!string.IsNullOrEmpty(item.Text))
                {
                    WriteColored($"{item.Text}", ConsoleColor.Yellow);
                }
                else
                {
                    Console.WriteLine();
                }
            }
            else if (item.Type == MenuItemType.Checkbox)
            {
                string checkbox = item.IsChecked ? "[√]" : "[ ]";
                string prefix = isSelected ? "> " : "  ";
                ConsoleColor color = item.IsChecked ? ConsoleColor.Green : ConsoleColor.Gray;
                WriteMenuLine(prefix, $"{checkbox} {item.Text}", color, isSelected);
            }
            else if (item.Type == MenuItemType.Action)
            {
                string prefix = isSelected ? "> " : "  ";
                WriteMenuLine(prefix, item.Text, ConsoleColor.White, isSelected);
            }
        }
    }

    private static int GetPreviousSelectableIndex(List<MenuItem> items, int currentIndex)
    {
        int index = currentIndex;
        do
        {
            index--;
            if (index < 0) index = items.Count - 1;
        } while (items[index].Type == MenuItemType.Header && index != currentIndex);
        return index;
    }

    private static int GetNextSelectableIndex(List<MenuItem> items, int currentIndex)
    {
        int index = currentIndex;
        do
        {
            index++;
            if (index >= items.Count) index = 0;
        } while (items[index].Type == MenuItemType.Header && index != currentIndex);
        return index;
    }

    private static bool IsChecked(List<MenuItem> menuItems, string text)
    {
        foreach (var item in menuItems)
        {
            if (item.Type == MenuItemType.Checkbox && item.Text == text)
                return item.IsChecked;
        }
        return false;
    }

    private static bool ExecuteTraining(TrainingConfig config, List<MenuItem> menuItems, string? commandLine = null)
    {
        bool trainFlash = IsChecked(menuItems, "Flash 模型");
        bool trainStandard = IsChecked(menuItems, "Standard 模型");
        bool trainPro = IsChecked(menuItems, "Pro 模型");

        if (!trainFlash && !trainStandard && !trainPro)
        {
            Console.WriteLine("\n请至少选择一个模型进行训练！");
            return false;
        }

        // 特征统一由 ModelTrainer 按模型类型从持久化缓存加载/提取，数据加载阶段只建立样本清单。
        DataLoadMode mode = DataLoadMode.ProMetadataOnly;

        var selectedModels = new List<string>();
        if (trainStandard) selectedModels.Add("Standard");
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
                // train-all（同时训练 Pro 与 Standard/Flash）：只构建一次 Pro 特征缓存，
                // Standard / Flash 从 Pro 混合特征对应的切片派生，避免整份数据集重复提取。
                if (trainPro && (trainStandard || trainFlash))
                    trainer.EnableSharedProFeatureSource();
                var testSamples = SelectPredictionSamples(data);
                var outcomes = new List<TrainingModelOutcome>();
                var totalStopwatch = System.Diagnostics.Stopwatch.StartNew();
                int stage = 0;
                int stageCount = selectedModels.Count;

                // 单个模型失败只结束该阶段（标记失败、记录结果），不中断其余模型。
                if (trainStandard)
                {
                    stage++;
                    var stageStopwatch = System.Diagnostics.Stopwatch.StartNew();
                    TrainingUi.Stage("Standard", "训练 Standard 模型", stage, stageCount);
                    ITransformer? model = null;
                    string? failure = null;
                    try
                    {
                        config.PrintStandardConfig();
                        model = trainer.TrainModel(data);
                        // TrainCore 没有有效数据时返回 null：不能直接拿去预测。
                        if (model == null)
                            TrainingUi.Error("Standard 模型训练失败，跳过预测测试。");
                        else
                        {
                            TrainingUi.Info("对部分样本进行预测测试:");
                            WritePredictionPairs(testSamples, sample => trainer.Predict(model, sample));
                        }
                    }
                    catch (Exception ex)
                    {
                        failure = ex.Message;
                        Console.WriteLine($"堆栈跟踪: {ex.StackTrace}");
                    }

                    stageStopwatch.Stop();
                    TrainingUi.StageEnd("Standard", model != null, stageStopwatch.Elapsed, failure);
                    outcomes.Add(new TrainingModelOutcome(
                        "Standard", model != null, stageStopwatch.Elapsed, config.ModelPath, config.OnnxPath, trainer.LastTrainingMetrics));
                    if (model != null)
                    {
                        TrainingUi.Success($"ML.NET 模型已保存至: {config.ModelPath}");
                        TrainingUi.Success($"ONNX 模型已保存至: {config.OnnxPath}");
                    }
                }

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
                // 交互训练由界面驱动等待按键，提示留在训练输出区域并持续刷新。
                if (commandLine == null)
                    TrainingUi.WaitForKey("训练结束，按任意键退出...");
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
            TrainingUi.EndSession();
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

    private static void ExecuteCleaning(TrainingConfig config, List<MenuItem> menuItems)
    {
        bool proCheck = IsChecked(menuItems, "含Pro兼容性检查");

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
