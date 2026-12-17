"""Single Windows entry point for Leaper playback."""

import argparse
import subprocess
import sys


def menu():
    print("""
    LEAPER  |  运动演示

    1   自由走跑 · 平地（默认）
    2   复杂地形 · 混合地图
    3   断腿演示 · 混合地图
    4   机械兽 · 双策略实验（平地）
    0   退出

    WASD 移动    Shift 奔跑    1–9 切换地形
    左键旋转    右键平移    滚轮缩放    Tab 切换视角    F 跟随    H 重置相机
    Z/X/C/V 断腿    R 重置    Esc 退出
""")
    while True:
        choice = input("请选择，直接回车开始试玩 > ").strip() or "1"
        if choice in ("0", "1", "2", "3", "4"):
            return ("exit", "walk", "terrain", "tripod", "beast")[int(choice)]


def main():
    parser = argparse.ArgumentParser(prog="play.cmd", allow_abbrev=False)
    modes = ("walk", "wasd", "terrain", "tripod", "beast")
    args = sys.argv[1:] or [menu()]
    if args[0] == "exit":
        return 0
    mode = args.pop(0) if args[0] in modes else "walk"
    parser.description = "play.cmd [walk | wasd | terrain | tripod | beast] [options]"
    parser.add_argument("--seed", type=int)
    parser.add_argument("--difficulty", type=float)
    parser.add_argument(
        "--kind", default="flat" if mode in ("walk", "wasd", "beast") else "mixed"
    )
    parser.add_argument(
        "--tripod-demo",
        choices=("fl", "fr", "rl", "rr"),
        default="fl" if mode == "tripod" else None,
    )
    options, extra = parser.parse_known_args(args)
    if options.seed is not None or options.difficulty is not None:
        build = [sys.executable, "scripts/build_leaper_extreme.py", "--live-only"]
        if options.seed is not None:
            build += ["--seed", str(options.seed)]
        if options.difficulty is not None:
            build += ["--difficulty", str(options.difficulty)]
        status = subprocess.call(build)
        if status:
            return status
    cmd = [sys.executable, "play_leaper_live.py", "--kind", options.kind]
    if mode == "beast":
        cmd += [
            "--checkpoint",
            "data/leaper/policies/mechanical_turn/checkpoints/agent_iter_40.pt",
        ]
    if options.tripod_demo:
        cmd += ["--tripod-demo", options.tripod_demo]
    print("正在加载 Leaper，首次启动可能需要一些时间…")
    return subprocess.call(cmd + extra)


if __name__ == "__main__":
    sys.exit(main())
