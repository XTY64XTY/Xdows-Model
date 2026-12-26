"""Windows console smoke test. Run with pywinpty and a built Maker executable."""

import os
import re
import sys
import time

from winpty import PTY


def wait_for(terminal, expected, scenario, unchanged=()):
    deadline = time.monotonic() + 3
    output = ""
    while time.monotonic() < deadline:
        chunk = terminal.read()
        if "\x1b[c" in chunk:
            terminal.write("\x1b[?1;2c")  # Answer ConPTY's device attributes query.
        output += chunk
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", output)
        for word in unchanged:
            if word in text:
                raise AssertionError(f"{scenario}: repainted unchanged {word!r}")
        if all(word in text for word in expected):
            return
        time.sleep(0.01)
    missing = [word for word in expected if word not in text]
    raise AssertionError(f"{scenario}: missing {missing}")


def mouse(terminal, button, x, y):
    terminal.write(f"\x1b[<{button};{x};{y}M")
    if button == 0:
        terminal.write(f"\x1b[<0;{x};{y}m")


def check_menu(executable):
    terminal = PTY(80, 14)
    terminal.spawn(os.path.abspath(executable))
    try:
        wait_for(terminal, ["Flash", "退出程序"], "initial menu")
        terminal.write(" ")
        wait_for(terminal, ["[✓] Flash"], "select Flash")
        # Do not send any key during the resize sequence.
        terminal.set_size(80, 30)
        wait_for(terminal, ["数据目录", "[✓] Flash"], "grow height without input")
        terminal.set_size(40, 30)
        wait_for(terminal, ["Xdows Model", "[✓] Flash"], "shrink width without input")
        terminal.set_size(120, 30)
        wait_for(terminal, [r"/_/\_\__,_|", "By Shiyi", "[✓] Flash", "特征缓存"], "restore banner")
        static = ["By Shiyi", "模型训练", "样本清洗", "数据目录"]
        mouse(terminal, 35, 20, 13)
        wait_for(terminal, ["[✓] Flash", "› [ ] Pro 模型"], "hover Pro below the banner", static + ["开始训练"])
        mouse(terminal, 0, 20, 13)
        wait_for(terminal, ["› [✓] Pro 模型", "Flash + Pro"], "click Pro once", static + ["Flash 模型"])
        mouse(terminal, 64, 20, 13)
        wait_for(terminal, ["› [✓] Flash", "[✓] Pro 模型"], "wheel up", static + ["开始训练"])
        terminal.set_size(40, 24)
        wait_for(terminal, ["Xdows Model", "› [✓] Flash"], "retain focus on resize")
        mouse(terminal, 35, 10, 5)
        wait_for(terminal, ["› [✓] Pro 模型"], "hover Pro after reflow")
        mouse(terminal, 0, 10, 5)
        wait_for(terminal, ["› [ ] Pro 模型", "开始训练", "Flash"], "click Pro after reflow", static + ["Flash 模型"])
    finally:
        terminal.write("\x1b")
    print("PASS: resize, banner, keyboard selection and partial repaint on hover, wheel and click.")


if __name__ == "__main__":
    check_menu(sys.argv[1])
