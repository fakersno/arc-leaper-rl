"""Validate standalone project artifacts without CUDA dependencies."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    release = ROOT / "data/leaper/policies/extreme_v4"
    provenance = json.loads((release / "provenance.json").read_text())
    checkpoint = release / "checkpoints/agent_iter_3000.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == provenance["checkpoint_sha256"]
    assert provenance["maximum_difficulty_fully_passed"] is False
    spec = json.loads((release / "policy_spec.json").read_text())
    assert spec["input_shape"] == ["batch", 144]
    assert spec["output_shape"] == ["batch", 12]
    manifest = json.loads((ROOT / "media/manifest.json").read_text())
    for asset in manifest["assets"]:
        path = ROOT / asset["path"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"], path
    for name in ["README.md", "media/README.md", "LEAPER_TECHNICAL_REPORT.md"]:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        assert text.count("```") % 2 == 0, name
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = path.parent / unquote(link.split("#", 1)[0])
            assert target.exists(), (name, link)
    for name in ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "SOURCE_PROVENANCE.md"]:
        assert (ROOT / name).is_file(), name
    print(
        f"Validated checkpoint, policy interface, {len(manifest['assets'])} media assets and document links"
    )


if __name__ == "__main__":
    main()
