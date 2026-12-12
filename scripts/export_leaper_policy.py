"""Export a small CPU-capable actor including its observation normalizer.

Validate exported outputs against actual native-policy observations/actions.
The IK reference and joint PD controller remain necessary (see policy_spec).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from instantmimic.play.config import load_artifact_playback_runtime


class LeaperActor(nn.Module):
    def __init__(self, payload):
        super().__init__()
        state = payload["network"]
        self.register_buffer("mean", payload["obs_scaler"]["running_mean"].float())
        self.register_buffer(
            "std", payload["obs_scaler"]["running_variance"].float().sqrt()
        )
        self.register_buffer("scale", state["action_mean_scale"].float())
        layers = []
        for index in [0, 2, 4]:
            w = state[f"actor_trunk.{index}.weight"]
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(state[f"actor_trunk.{index}.bias"])
            layers.extend([layer, nn.ELU()])
        w = state["policy_head.weight"]
        head = nn.Linear(w.shape[1], w.shape[0])
        head.weight.data.copy_(w)
        head.bias.data.copy_(state["policy_head.bias"])
        layers.append(head)
        self.actor = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized = ((observations - self.mean) / (self.std + 1e-8)).clamp(-5.0, 5.0)
        return self.actor(normalized) * self.scale


def export(checkpoint, replay, destination):
    torch.set_num_threads(1)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    artifact = load_artifact_playback_runtime(checkpoint, num_envs=1)
    action_scale = float(artifact.execution_config.env.action_scale)
    running = "Run" in artifact.semantic_config.task
    extreme = "Extreme" in artifact.semantic_config.task
    terrain = "Terrain" in artifact.semantic_config.task or extreme
    actor = LeaperActor(payload).eval()
    saved = np.load(replay)
    observations = torch.from_numpy(saved["observations"])
    native = torch.from_numpy(saved["actions"])
    with torch.inference_mode():
        error = float((actor(observations) - native).abs().max())
    if error > 2e-4:
        raise RuntimeError(f"Export differs from native inference: max error {error}")
    destination.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(actor)
    scripted.save(str(destination / "leaper_actor.ts"))
    loaded = torch.jit.load(str(destination / "leaper_actor.ts"))
    with torch.inference_mode():
        torch.testing.assert_close(loaded(observations), actor(observations))
    spec = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        input_shape=["batch", int(actor.mean.numel())],
        output_shape=["batch", 12],
        native_max_absolute_error=error,
        observation_order={
            "0": "root height",
            "1:4": "body-frame linear velocity",
            "4:7": "root angular velocity * 0.25 (MuJoCo freejoint body frame)",
            "7:10": "gravity direction in body frame",
            "10:13": "forward/lateral/yaw commands",
            "13:25": "joint angles radians",
            "25:37": "joint velocities * .1 clipped +/-5",
            "37:49": "previous clipped policy output",
            "49:51": "sin/cos phase",
            "51:63": "current IK reference joint angles",
        },
        joints=[
            f"{leg}_{j}"
            for leg in ["fl", "fr", "rl", "rr"]
            for j in ["yaw", "pitch", "knee"]
        ],
        units="metres, kilograms, radians",
        policy_hz=30,
        physics_hz=120,
        actuator_target=f"IK_reference + {action_scale} * clamp(actor_output, -2, 2)",
        gait_yaw_gain=float(saved["gait_yaw_gain"])
        if "gait_yaw_gain" in saved
        else 1.0,
        gait_static_idle=bool(saved["gait_static_idle"])
        if "gait_static_idle" in saved
        else False,
        kp=6000,
        kv=160,
        torque_limit=2500,
        controller_source="src/instantmimic/envs/leaper/run_kernels.py"
        if running
        else "src/instantmimic/envs/leaper/kernels.py",
        note="TorchScript contains actor and normalization. Phase/IK and PD physics are part of the controller.",
    )
    if terrain:
        spec["controller_source"] = "src/instantmimic/envs/leaper/terrain_kernels.py"
        spec["observation_order"]["0"] = (
            "root height relative to mean terrain under nominal feet"
        )
        spec["observation_order"]["63:144"] = (
            "9x9 heading-aligned heights at .75m spacing, relative to nominal foot terrain mean, clipped +/-2m"
        )
        spec["note"] = (
            "Actor and normalization only; terrain sampling, terrain-adaptive foot IK and PD physics remain part of the controller."
        )
    if extreme:
        spec.update(kp=9000, kv=200, torque_limit=5000)
        spec["controller_source"] = [
            "src/instantmimic/envs/leaper/extreme_kernels.py",
            "src/instantmimic/envs/leaper/extreme_v2.py",
        ]
        spec["observation_order"]["63:144"] = (
            "9x9 heading-aligned heights: forward -2..6m at 1m spacing, lateral -3..3m at .75m spacing; relative to nominal foot terrain mean; clipped +/-4m"
        )
        if "Slope" in artifact.semantic_config.task:
            spec["observation_order"]["1:4"] = (
                "heading-horizontal forward/lateral velocity and world vertical velocity"
            )
        if "Feedback" in artifact.semantic_config.task:
            spec["controller_source"].append(
                "src/instantmimic/envs/leaper/extreme_v3.py"
            )
        if "WalkRun" in artifact.semantic_config.task:
            spec["controller_source"].append(
                "src/instantmimic/envs/leaper/extreme_v5.py"
            )
            spec["gait"] = (
                "crawl below 4m/s internal stride command, blend to trot by 9m/s; duty .75 to .55"
            )
    (destination / "policy_spec.json").write_text(json.dumps(spec, indent=2))
    print(
        json.dumps(
            dict(
                export=str(destination / "leaper_actor.ts"),
                native_max_absolute_error=error,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    export(a.checkpoint, a.replay, a.destination)
