"""Validate standalone project artifacts without CUDA dependencies."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    weights = {
        "data/leaper/policies/direct11/checkpoints/best_agent.pt": "31549e4a3b86225b0987a22189168177e0a011d9994aa2a1013dfe4cab55baa4",
        "data/leaper/policies/amp_charge/checkpoints/best_agent.pt": "34724cdabcc091af3b3a0a1d2281fe29009793653cd28154985daff4276c2734",
        "data/leaper/policies/amp_charge/run_bundle/posture_net.pt": "76a080e97cfe2a23e749b26c74939ef0d2840642c6406c12881e17d19bbe9390",
        "data/leaper/policies/amp_field/checkpoints/best_agent.pt": "34724cdabcc091af3b3a0a1d2281fe29009793653cd28154985daff4276c2734",
        "data/leaper/policies/amp_field/run_bundle/posture_net.pt": "76a080e97cfe2a23e749b26c74939ef0d2840642c6406c12881e17d19bbe9390",
        "data/leaper/policies/amp_grip/checkpoints/best_agent.pt": "c0b2e45745376f587afe9622cf6c0ed931fe0edd7279b5fc96bea8163ced225a",
        "data/leaper/policies/amp_steps/checkpoints/best_agent.pt": "34724cdabcc091af3b3a0a1d2281fe29009793653cd28154985daff4276c2734",
        "data/leaper/policies/amp_steps/run_bundle/posture_net.pt": "76a080e97cfe2a23e749b26c74939ef0d2840642c6406c12881e17d19bbe9390",
        "data/leaper/posture_net.pt": "76a080e97cfe2a23e749b26c74939ef0d2840642c6406c12881e17d19bbe9390",
        "data/leaper/policies/rough/checkpoints/agent_iter_480.pt": "9e87c54d4905ec51efe205cd9b8089e935d66535948f3693862f390471b3f927",
        "data/leaper/policies/joint_native_dr/checkpoints/agent_iter_2000.pt": "b59a891d64a9dd6c1e681948eae841dc14c0665da884cd77d60601bf5285134f",
        "data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt": "3257817a59e96122751c187b027831fba36f8360e486cb098bb683c22e9e2ed8",
        "data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt": "f3d01623cd365eaeea84d2ed3dff15f830317e5e6a74d2bdacb53b99f9ba3fdc",
        "data/leaper/policies/feral_endurance/checkpoints/agent_iter_74104.pt": "0422ef08450d2bf45708a8bf66c7a6205d8afaeec2ed2c7b5bc443129087d64d",
        "data/leaper/policies/feral_field/checkpoints/agent_iter_150.pt": "ab4ad1bb10ce8304fc066c0e04164afe076e28d3109425e690872de15b17a99f",
        "data/leaper/policies/feral/checkpoints/agent_iter_180.pt": "4fb13e77d0032ddefe5fd00c90f7243cab423b4b61642396c5eb9bb968f82b36",
        "data/leaper/policies/navigator/checkpoints/agent_iter_60.pt": "ef4f9630bf346ac383af75780d23b353bc6a58a6dfce6aa8d8c3091757a03ecd",
        "data/leaper/policies/indoor/checkpoints/agent_iter_60.pt": "883fbe810787218308af386c444d032bbab0241d269f6eabe5770d4ff92fc2ad",
        "data/leaper/policies/cloud/checkpoints/agent_iter_40.pt": "0727eed404941cd7b12bb67b27864553bec9c63e0b57d284234946e9c223303a",
        "data/leaper/policies/pursuit/checkpoints/agent_iter_240.pt": "511d202da02b38bab153b89a135436b4c8d098a9715eea4595e9209fb25ce741",
        "data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt": "330ffeba6a7f5538ddae441ed4a48f491d7b5e10847775af138d8fa9767f94ba",
        "data/leaper/policies/arc_beast_turn/checkpoints/agent_iter_120.pt": "217f4297468056b337b2f832bedec54be7d1c674f30f7aca3e3b448c92ca99ee",
        "data/leaper/policies/mechanical_turn/checkpoints/agent_iter_40.pt": "b61fa64e3a9ae90cd29b428e4472539538851a71230320d178304a2035efb70a",
        "data/leaper/policies/mechanical/checkpoints/agent_iter_40.pt": "85e40b502d6b40bad8b938e616479e1bda7ae770523983808247a14306294e2f",
        "data/leaper/policies/contact/checkpoints/agent_iter_80.pt": "89e131a8e90aa265b07546c571741c3a71af95577dbdad143653b90abbb83082",
        "data/leaper/policies/steering/checkpoints/agent_iter_240.pt": "32023ec41519f7b9a43cf91b4bcff30abfde28ef3dd9673f906eba8f7c641d0d",
        "data/leaper/policies/tripod/ars.npy": "8b6dbe0d8a7541b61ba19e2b592392619ebb87aa63c186571514c3aceae884a1",
        "data/leaper/policies/tripod_rl/checkpoints/agent_iter_5000.pt": "878110c437c45e5f0e9b04806a18e9a1943b8044c3808144987d4040f8dd3e32",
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
        "LEAPER_JOINT_NATIVE.md",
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
