from pathlib import Path

from scripts.launch import discover_models


def test_discover_models_finds_builtin_and_trained():
    models = discover_models(Path("."))
    names = {m["name"] for m in models}
    assert "contact" in names
    assert "mechanical" in names
    assert "arc_beast" in names
    assert "arc_beast_turn" in names
    assert "joint_native" in names
    assert "joint_native_dr" in names
    arc_turn = next(m for m in models if m["name"] == "arc_beast_turn")
    assert arc_turn["straight"] is not None
    assert "arc_beast" in str(arc_turn["straight"])


def test_charge_menu_keeps_direct_baseline(monkeypatch):
    from scripts import launch

    for choice, checkpoint in [
        ("9", launch.JOINT_NATIVE_DR), ("10", launch.AMP_CHARGE), ("11", launch.DIRECT11)
    ]:
        calls = []
        monkeypatch.setattr("builtins.input", lambda _, key=choice: key)
        monkeypatch.setattr(launch.sys, "argv", ["launch.py"])
        monkeypatch.setattr(launch.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
        assert launch.main() == 0
        cmd = calls[0]
        assert cmd[cmd.index("--checkpoint") + 1] == str(checkpoint)
        assert "--flat-policy" not in cmd
        assert cmd[cmd.index("--kind") + 1] == "flat"
        assert ("--field-checkpoint" in cmd) == (choice in ("10", "11"))
        if choice == "11":
            assert cmd[cmd.index("--field-checkpoint") + 1] == str(checkpoint)
            assert "--steps-checkpoint" not in cmd
        if choice == "10":
            assert cmd[cmd.index("--field-checkpoint") + 1] == str(launch.AMP_FIELD)
            assert cmd[cmd.index("--steps-checkpoint") + 1] == str(launch.AMP_STEPS)
