using System.Text;
using Xdows_Model_Config;
using static Xdows_Model_Maker.TrainingUi;

namespace Xdows_Model_Maker;

internal sealed class TrainingMenu(TrainingConfig config)
{
    internal enum Item { Flash, Pro, Train, ProCheck, Clean, Copy, Exit, ConfirmClean }

    private const string Highlight = "\x1b[48;2;24;63;76m";
    private Item _selected;
    private bool _confirmClean;
    private readonly Dictionary<int, Item> _rows = new();
    private int _firstLine;
    private int _left;
    private int _right;
    private (int Columns, int Height) _lastSize;
    private string[]? _lastFrame;
    public bool TrainFlash { get; private set; }
    public bool TrainPro { get; private set; }
    public bool CheckPro { get; private set; }

    public Item ReadAction()
    {
        // 复制产物等操作会在菜单外写入控制台，返回时需要重建整页。
        _lastFrame = null;
        using var input = new ConsoleMenuInput();
        while (true)
        {
            ConsoleKey key = ReadMenuKey(input);
            if (_confirmClean)
            {
                _confirmClean = false;
                _selected = Item.Clean;
                if (key == ConsoleKey.Y)
                    return Item.Clean;
                continue;
            }

            switch (key)
            {
                case ConsoleKey.Escape:
                    return Item.Exit;
                case ConsoleKey.UpArrow:
                    _selected = _selected == Item.Flash ? Item.Exit : _selected - 1;
                    break;
                case ConsoleKey.DownArrow:
                    _selected = _selected == Item.Exit ? Item.Flash : _selected + 1;
                    break;
                case ConsoleKey.Spacebar:
                case ConsoleKey.Enter:
                    switch (_selected)
                    {
                        case Item.Flash: TrainFlash = !TrainFlash; break;
                        case Item.Pro: TrainPro = !TrainPro; break;
                        case Item.ProCheck: CheckPro = !CheckPro; break;
                        case Item.Train when !TrainFlash && !TrainPro:
                            _selected = Item.Flash;
                            break;
                        case Item.Clean when key == ConsoleKey.Enter:
                            _confirmClean = true;
                            break;
                        default:
                            if (key == ConsoleKey.Enter)
                                return _selected;
                            break;
                    }
                    break;
            }
        }
    }

    private ConsoleKey ReadMenuKey(ConsoleMenuInput input)
    {
        (int Width, int Height) last = (-1, -1);
        while (true)
        {
            (int Width, int Height) size = ColorsEnabled ? (Console.WindowWidth, Console.WindowHeight) : (80, 24);
            if (size != last)
            {
                Draw(size.Width, size.Height);
                last = size;
            }
            if (input.Read() is not { } e)
                continue;
            if (e.Key != 0)
                return e.Key;
            if (e.Column < _left || e.Column >= _right || e.Row < 0 || e.Row >= size.Height ||
                !_rows.TryGetValue(e.Row + _firstLine, out Item item))
                continue;
            if (_confirmClean && item is not (Item.Clean or Item.ConfirmClean))
                continue;
            if (e.Click && _confirmClean)
                return item == Item.ConfirmClean ? ConsoleKey.Y : ConsoleKey.N;
            if (item != _selected)
            {
                _selected = item;
                if (!e.Click)
                    Draw(size.Width, size.Height);
            }
            if (e.Click)
                return ConsoleKey.Enter;
        }
    }

    private void Draw(int columns, int height)
    {
        int width = Math.Clamp(columns - (columns < 48 ? 2 : 4), 1, 92);
        bool showArt = ColorsEnabled && columns >= BannerWidth && height >= 20;
        if (showArt)
            width = Math.Max(width, BannerWidth);
        _left = Math.Max(0, (columns - width) / 2);
        _right = _left + width;
        _rows.Clear();
        bool spacious = showArt ? height >= 28 : height >= 17;
        var lines = new List<string>();
        int focus = 0;

        void Group(string title)
        {
            if (spacious)
                lines.Add("");
            if (height >= 12)
                lines.Add(Section(width, title));
        }

        void Row(Item item, string label, string detail = "", bool? check = null, string? color = null)
        {
            _rows.Add(lines.Count, item);
            bool active = _selected == item;
            if (active)
                focus = lines.Count;
            string lead = active ? $"{Highlight}{Accent}{Bold} › " : "   ";
            string mark = check switch { true => $"{Green}[✓] ", false => $"{Slate}[ ] ", null => "" };
            string left = $"{lead}{mark}{color ?? (check == true ? Green : Plain)}{label}";
            string right = $"{(active ? Soft : Slate)}{detail}  ";
            lines.Add(PadAnsi(Pair(width, left, right), width) + Reset);
        }

        string selection = (TrainFlash, TrainPro) switch
        {
            (true, true) => "Flash + Pro",
            (true, false) => "Flash",
            (false, true) => "Pro",
            _ => "请先选择模型"
        };
        if (showArt)
            lines.AddRange(Banner(width, framed: true));
        else
            lines.Add(Header(width, "训练器", $"{Slate}By Shiyi{Reset} "));
        Group("模型训练");
        Row(Item.Flash, "Flash 模型", $"{FeatureSchema.FlashFeatureCount:N0} 维 · {config.FlashNumberOfIterations:N0} 轮", TrainFlash);
        Row(Item.Pro, "Pro 模型", $"{FeatureSchema.ProHybridFeatureCount:N0} 维 · {config.ProNumberOfIterations:N0} 轮", TrainPro);
        Row(Item.Train, "▶ 开始训练", selection, color: TrainFlash || TrainPro ? Green : Slate);

        Group("样本清洗");
        Row(Item.ProCheck, "Pro 兼容性检查", CheckPro ? "已启用" : "未启用", CheckPro);
        string targets = CheckPro ? "Pro 不兼容文件" : "非 PE 文件";
        if (_confirmClean)
        {
            // 原位置是取消，避免连续点击两次直接删除文件。
            Row(Item.Clean, "取消清洗", "N");
            Row(Item.ConfirmClean, $"确认删除{targets}", "Y", color: Amber);
        }
        else
            Row(Item.Clean, "开始清洗", $"删除{targets}", color: Amber);

        Group("其他操作");
        Row(Item.Copy, "复制产物到调用器", "ONNX + 阈值清单");
        Row(Item.Exit, "退出程序");

        if (height >= lines.Count + (spacious ? 6 : 5))
        {
            Group("数据目录");
            string indent = width >= 40 ? "   " : "";
            lines.Add($"{indent}{Slate}黑样本    {Soft}{config.BlackFolder}{Reset}");
            lines.Add($"{indent}{Slate}白样本    {Soft}{config.WhiteFolder}{Reset}");
            lines.Add($"{indent}{Slate}特征缓存  {Soft}{config.FeatureCacheFolder}{Reset}");
        }

        // 为光标留出一行；极矮的窗口始终让当前选项留在可见区域。
        int visible = Math.Max(1, height - 1);
        _firstLine = Math.Max(0, focus - visible + 1);
        if (!ColorsEnabled)
        {
            Console.WriteLine(string.Join(Environment.NewLine, lines.Select(StripAnsi)));
            return;
        }

        string[] rows = lines.Skip(_firstLine).Take(visible).ToArray();
        bool full = _lastFrame == null || _lastSize != (columns, height);
        var frame = new StringBuilder();
        for (int i = 0; i < rows.Length; i++)
        {
            if (!full && i < _lastFrame!.Length && rows[i] == _lastFrame[i])
                continue;

            if (full)
                frame.Append($"\x1b[{i + 1};1H\x1b[K").Append(' ', _left).Append(TruncateAnsi(rows[i], width));
            else
                frame.Append($"\x1b[{i + 1};{_left + 1}H").Append(PadAnsi(rows[i], width));
        }
        // 光标停在菜单下方；仅在首次显示、缩放或菜单收短时清除尾部。
        bool clearTail = full || rows.Length < _lastFrame!.Length;
        if (frame.Length == 0 && !clearTail)
            return;
        if (rows.Length < height)
        {
            frame.Append($"\x1b[{rows.Length + 1};1H");
            if (clearTail)
                frame.Append("\x1b[0J");
        }
        Console.Write(frame.ToString());
        _lastFrame = rows;
        _lastSize = (columns, height);
    }
}
