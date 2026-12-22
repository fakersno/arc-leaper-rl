"""Single Windows entry point for Leaper playback."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

FERAL = Path("data/leaper/policies/feral_endurance/checkpoints/agent_iter_74104.pt")
JOINT_NATIVE = Path("data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt")
JOINT_NATIVE_DR = Path("data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt")
DIRECT11 = Path("data/leaper/policies/direct11/checkpoints/best_agent.pt")
AMP_CHARGE = Path("data/leaper/policies/amp_charge/checkpoints/best_agent.pt")
AMP_FIELD = Path("data/leaper/policies/amp_field/checkpoints/best_agent.pt")
AMP_STEPS = Path("data/leaper/policies/amp_steps/checkpoints/best_agent.pt")
CLOUD = Path("data/leaper/policies/cloud/checkpoints/agent_iter_40.pt")
PURSUIT = Path("data/leaper/policies/pursuit/checkpoints/agent_iter_240.pt")
ARC_BEAST_STRAIGHT = Path(
    "data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt"
)
ARC_BEAST_TURN = Path(
    "data/leaper/policies/arc_beast_turn/checkpoints/agent_iter_120.pt"
)


def _iter_num(path: Path) -> int:
    match = re.search(r"agent_iter_(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1


def _latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    best = ckpt_dir / "best_agent.pt"
    candidates = sorted(ckpt_dir.glob("agent_iter_*.pt"), key=_iter_num)
    if candidates:
        return candidates[-1]
    return best if best.is_file() else None


def discover_models(root: Path = Path(".")) -> list[dict]:
    """Scan built-in and trained Leaper checkpoints, pairing turn models with straight ones."""
    models = []
    straight_by_name = {}

    policies_dir = root / "data" / "leaper" / "policies"
    if policies_dir.is_dir():
        for entry in sorted(policies_dir.iterdir()):
            ckpt = _latest_checkpoint(entry / "checkpoints")
            if ckpt is None:
                continue
            item = {
                "source": "内置",
                "name": entry.name,
                "label": f"[内置] {entry.name} ({ckpt.name})",
                "checkpoint": ckpt,
                "straight": None,
            }
            models.append(item)
            if not entry.name.endswith("_turn") and entry.name != "steering":
                straight_by_name[entry.name] = ckpt

    logs_dir = root / "logs" / "ppo" / "leaper"
    if logs_dir.is_dir():
        for exp_dir in sorted(logs_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            runs = sorted(
                (r for r in exp_dir.iterdir() if r.is_dir()),
                key=lambda p: p.name,
                reverse=True,
            )
            for run_dir in runs:
                ckpt = _latest_checkpoint(run_dir / "checkpoints")
                if ckpt is None:
                    continue
                item = {
                    "source": "训练",
                    "name": exp_dir.name,
                    "label": f"[训练] {exp_dir.name} ({run_dir.name[:19]}, {ckpt.name})",
                    "checkpoint": ckpt,
                    "straight": None,
                }
                models.append(item)
                if not exp_dir.name.endswith("_turn") and exp_dir.name not in straight_by_name:
                    straight_by_name[exp_dir.name] = ckpt

    for item in models:
        name = item["name"]
        if name.endswith("_turn"):
            base = name[: -len("_turn")]
            if base in straight_by_name:
                item["straight"] = straight_by_name[base]
        elif name == "steering" and "contact" in straight_by_name:
            item["straight"] = straight_by_name["contact"]

    return models


def select_model_interactive(root: Path = Path(".")) -> tuple[Path, Path | None, str] | None:
    models = discover_models(root)
    if not models:
        print("未在 data/leaper/policies 或 logs/ppo/leaper 中找到任何可用模型。")
        return None
    print("\n    可用运动模型列表：\n")
    for idx, item in enumerate(models, start=1):
        pair_tag = f"  (自动配对直行: {item['straight'].parent.parent.parent.name})" if item["straight"] else ""
        print(f"    {idx:>2}  {item['label']}{pair_tag}")
    print("     0  返回")
    while True:
        raw = input("\n请输入模型编号 > ").strip()
        if raw == "0":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(models):
            chosen = models[int(raw) - 1]
            break
    terrain = input("选择地形: 1 平地（默认） / 2 混合地形 > ").strip() or "1"
    kind = "mixed" if terrain == "2" else "flat"
    return chosen["checkpoint"], chosen["straight"], kind


def menu():
    print("""
    LEAPER  |  运动演示

    1   自由走跑 · 平地（默认）
    2   复杂地形 · 混合地图
    3   断腿演示 · 混合地图
    4   机械兽 · 旧版双策略（平地）
    5   ARC 机械兽 · 新版双策略（推荐，平地）
    6   选择其他运动模型（自动扫描已训练/内置模型）
    7   追击模式 · 点云感知（P 显示采样点）
    8   猛兽步态 · 点云感知与自主导航
    9   纯直驱 · DR v3（域随机化）
   10   纯直驱 · 突袭 AMP 四足步态版（1–9 切换地形，Shift 冲刺，A/D 急转）
   11   纯直驱 · 独立训练（1–9 室外，0 室内，P 点云）
    0   退出

    WASD 移动    Shift 奔跑    Space 向前大跳    1–9 切换地形
    左键旋转    右键平移    滚轮缩放    Tab 切换视角    F 跟随    H 重置相机
    Z/X/C/V 断腿    R 重置    Esc 退出
""")
    while True:
        choice = input("请选择，直接回车开始试玩 > ").strip() or "1"
        if choice == "11":
            return "direct11"
        if choice == "10":
            return "charge"
        if choice in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
            return (
                "exit",
                "walk",
                "terrain",
                "tripod",
                "beast",
                "arc_beast",
                "models",
                "pursuit",
                "feral",
                "joint_native",
            )[int(choice)]


def main():
    parser = argparse.ArgumentParser(prog="play.cmd", allow_abbrev=False)
    modes = (
        "walk",
        "wasd",
        "terrain",
        "tripod",
        "beast",
        "arc_beast",
        "models",
        "pursuit",
        "feral",
        "joint_native",
        "charge",
        "direct11",
    )
    args = sys.argv[1:] or [menu()]
    if args[0] == "exit":
        return 0
    mode = args.pop(0) if args[0] in modes else "walk"
    parser.description = "play.cmd [" + " | ".join(modes) + "] [options]"
    parser.add_argument("--cloud", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--difficulty", type=float)
    parser.add_argument(
        "--kind",
        default="flat"
        if mode in ("walk", "wasd", "beast", "arc_beast", "pursuit", "feral", "joint_native", "charge", "direct11")
        else "mixed",
    )
    parser.add_argument(
        "--tripod-demo",
        choices=("fl", "fr", "rl", "rr"),
        default="fl" if mode == "tripod" else None,
    )
    options, extra = parser.parse_known_args(args)

    selected_ckpt = None
    selected_straight = None
    selected_kind = options.kind
    if mode == "models":
        picked = select_model_interactive()
        if picked is None:
            return 0
        selected_ckpt, selected_straight, selected_kind = picked

    if options.seed is not None or options.difficulty is not None:
        build = [sys.executable, "scripts/build_leaper_extreme.py", "--live-only"]
        if options.seed is not None:
            build += ["--seed", str(options.seed)]
        if options.difficulty is not None:
            build += ["--difficulty", str(options.difficulty)]
        status = subprocess.call(build)
        if status:
            return status

    cmd = [sys.executable, "play_leaper_live.py", "--kind", selected_kind]
    if mode == "direct11":
        cmd += ["--checkpoint", str(DIRECT11), "--field-checkpoint", str(DIRECT11), "--show-cloud"]
    elif mode == "charge":
        cmd += ["--checkpoint", str(AMP_CHARGE), "--field-checkpoint", str(AMP_FIELD),
                "--steps-checkpoint", str(AMP_STEPS)]
    elif mode == "feral":
        cmd += ["--checkpoint", str(FERAL)]
    elif mode == "joint_native":
        policy = JOINT_NATIVE_DR if JOINT_NATIVE_DR.is_file() else JOINT_NATIVE
        cmd += ["--checkpoint", str(policy)]
    elif mode == "pursuit":
        policy = CLOUD if options.cloud else PURSUIT
        cmd += ["--checkpoint", str(policy)]
    elif mode == "beast":
        cmd += [
            "--checkpoint",
            "data/leaper/policies/mechanical_turn/checkpoints/agent_iter_40.pt",
        ]
    elif mode == "arc_beast":
        if ARC_BEAST_TURN.is_file() and ARC_BEAST_STRAIGHT.is_file():
            cmd += [
                "--checkpoint",
                str(ARC_BEAST_TURN),
                "--straight",
                str(ARC_BEAST_STRAIGHT),
            ]
        else:
            models = discover_models()
            match = next((m for m in models if m["name"] == "arc_beast_turn"), None)
            if match is None:
                print("未找到 arc_beast_turn 权重，请先训练或使用模式 6 选择其他模型。")
                return 1
            cmd += ["--checkpoint", str(match["checkpoint"])]
            if match["straight"]:
                cmd += ["--straight", str(match["straight"])]
    elif mode == "models" and selected_ckpt is not None:
        cmd += ["--checkpoint", str(selected_ckpt)]
        if selected_straight is not None:
            cmd += ["--straight", str(selected_straight)]

    if options.tripod_demo:
        cmd += ["--tripod-demo", options.tripod_demo]
    print("正在加载 Leaper，首次启动可能需要一些时间…")
    return subprocess.call(cmd + extra)


if __name__ == "__main__":
    sys.exit(main())
