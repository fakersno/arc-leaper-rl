"""Validate standalone project artifacts without CUDA dependencies."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    weights = {
        "data/leaper/policies/pursuit/checkpoints/agent_iter_240.pt": "511d202da02b38bab153b89a135436b4c8d098a9715eea4595e9209fb25ce741",
        "data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt": "330ffeba6a7f5538ddae441ed4a48f491d7b5e10847775af138d8fa9767f94ba",
        "data/leaper/policies/arc_beast_turn/checkpoints/agent_iter_120.pt": "217f4297468056b337b2f832bedec54be7d1c674f30f7aca3e3b448c92ca99ee",
        "data/leaper/policies/mechanical_turn/checkpoints/agent_iter_40.pt": "b61fa64e3a9ae90cd29b428e4472539538851a71230320d178304a2035efb70a",
        "data/leaper/policies/mechanical/checkpoints/agent_iter_40.pt": "85e40b502d6b40bad8b938e616479e1bda7ae770523983808247a14306294e2f",
        "data/leaper/policies/contact/checkpoints/agent_iter_80.pt": "89e131a8e90aa265b07546c571741c3a71af95577dbdad143653b90abbb83082",
        "data/leaper/policies/steering/checkpoints/agent_iter_240.pt": "32023ec41519f7b9a43cf91b4bcff30abfde28ef3dd9673f906eba8f7c641d0d",
        "data/leaper/policies/tripod/ars.npy": "8b6dbe0d8a7541b61ba19e2b592392619ebb87aa63c186571514c3aceae884a1",
    }
    for name, digest in weights.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    manifest = json.loads((ROOT / "media/manifest.json").read_text())
    for asset in manifest["assets"]:
        path = ROOT / asset["path"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"], path
    for name in [
        "README.md",
        "media/README.md",
        "LEAPER_TRIPOD_RL.md",
        "LEAPER_CONTACT.md",
        "LEAPER_STEERING.md",
    ]:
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
        f"Validated {len(weights)} policy weights, {len(manifest['assets'])} media assets and document links"
    )


if __name__ == "__main__":
    main()
