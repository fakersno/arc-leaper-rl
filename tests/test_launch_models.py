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
