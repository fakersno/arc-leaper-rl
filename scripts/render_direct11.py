"""Render the published Direct11 policy with visual lidar. Run from repository root."""

from pathlib import Path
import subprocess
import cv2
import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch
import warp as wp
from instantmimic.envs.leaper.leap_skill import LeapSkill, LeapPhase, FlightServos, FootLoads
from omegaconf import open_dict

from scripts.launch import DIRECT11
from scripts.render_model_showcase import (
    configure_process,
    prepare_environment_runtime,
    load_artifact_playback_runtime,
    build_playback_agent_runtime,
    renderer_setup,
    render_frame,
)
from instantmimic.envs.leaper.extreme_terrain import KINDS


CAMERAS = {
    # (distance, elevation, azimuth offset): pulled back to keep the full body,
    # surrounding terrain and point cloud in frame with a calmer, wider composition.
    "indoor": (10.0, -19, 5),
    "stairs": (11.5, -18, 100),
    "leap": (11.5, -19, 140),
    "default": (11.5, -19, 140),
}


class Camera:
    def __init__(self, kind):
        self.distance, self.elevation, self.azimuth = CAMERAS.get(
            kind, CAMERAS["default"]
        )

    def apply(self, cam, yaw):
        cam.elevation = self.elevation
        cam.azimuth = np.degrees(yaw) + self.azimuth
        cam.distance = self.distance


@torch.inference_mode()
def capture(kind):
    indoor = kind == "indoor"
    runtime = load_artifact_playback_runtime(DIRECT11, num_envs=1, use_cuda_graph=True)
    cfg = runtime.execution_config.env.copy()
    with open_dict(cfg):
        scene = "feral" if indoor else "rubble" if kind == "leap" else kind
        cfg.sim.mjcf_path = str(Path(f"data/leaper/terrain/live_{scene}.xml").resolve())
        cfg.terrain_family = 0 if indoor else KINDS.index(scene)
        cfg.display_cloud = True
        cfg.record_leap = True
        cfg.push_prob = cfg.obs_noise_std = cfg.pounce_prob = 0.0
        cfg.action_gain_range = cfg.mass_range = cfg.friction_range = 0.0
        cfg.episode_length_s = 600.0
    env = gym.make(runtime.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    raw.set_spawn(-9, 0, 0)
    raw.set_command()
    obs, _ = env.reset()
    agent = build_playback_agent_runtime(
        cfg=runtime.semantic_config,
        env=env,
        checkpoint_path=DIRECT11,
        environment_cfg=cfg,
    ).agent
    action = torch.zeros((1, 12), device=raw.device)
    frames = []
    leap = LeapSkill(pursuit=True, predator=True, rough=not indoor)
    motors = FlightServos.from_warp(raw)
    loads = FootLoads(raw)
    for i in range(180):
        speed = 2.2 if i < 54 or kind == "blocks" else 5.4
        if kind == "leap" and i == 58:
            leap.trigger()
        raw.allow_high_jump = leap.allow_high_jump
        wrench, bias, blend = leap.step(
            raw.qpos[0].cpu().numpy(), raw.qvel[0].cpu().numpy(),
            ground_z=raw.terrain_state[0,0].item(),
            foot_loads=loads.read() if leap.active else None,
            support_force=wp.to_torch(raw.mjw_data.qfrc_constraint)[0,2].item()
                if leap.phase == LeapPhase.AIRBORNE else 0.0,
        )
        wp.to_torch(raw.mjw_data.qfrc_applied)[0,:6] = torch.as_tensor(wrench,device=raw.device)
        raw.set_command(speed*leap.command_gain, 0.0)
        raw._get_observations()
        agent.policy_mean_into(obs["policy"], action)
        motors.apply_policy(leap,bias,blend,action,float(cfg.action_scale))
        obs, _, done, trunc, _ = env.step(action)
        if done.item() or trunc.item():
            break
        frames.append(
            (raw.qpos[0].cpu().numpy().copy(), raw.cloud_cache[0].cpu().numpy().copy())
        )
    env.close()
    print(kind,len(frames),np.round(np.array([f[0][:3] for f in frames])[::20],2),flush=True)
    if len(frames) < 150:
        raise RuntimeError(f"{kind} failed before the end of the clip")
    print(kind, len(frames), frames[-1][0][:3], frames[35][1][:, 3].sum(), flush=True)
    np.savez(
        f"workspaces/direct11-render/{kind}.npz",
        q=[f[0] for f in frames],
        cloud=[f[1] for f in frames],
    )


def render(kind):
    indoor = kind == "indoor"
    path = Path("workspaces/direct11-render")
    clip = np.load(path / f"{kind}.npz")
    scene = "feral" if indoor else "rubble" if kind == "leap" else kind
    bundle = renderer_setup(f"data/leaper/terrain/live_{scene}.xml", terrain_lod=True)
    if indoor:
        bundle[3].geomgroup[4] = 1
    output = f"media/images/direct11-{kind}.gif"
    frame_dir = path / kind
    frame_dir.mkdir(exist_ok=True)
    for old in frame_dir.glob("*.png"):
        old.unlink()
    z = clip["q"][28, 2]
    frames = range(28, 178, 2)
    for n, i in enumerate(frames):
        q = clip["q"][i].astype(float)
        z += 0.23 * (q[2] - z)
        frame = render_frame(
            bundle, q, orbit=Camera(kind), camera_z=z, cloud=clip["cloud"][i]
        )
        img = cv2.resize(frame[90:630], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            str(frame_dir / f"{n:03}.png"),
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
        )
    bundle[-1].close()
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "15",
            "-i",
            str(frame_dir / "%03d.png"),
            "-filter_complex",
            "split[a][b];[a]palettegen=stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-frames:v",
            str(len(frames)),
            "-loop",
            "0",
            output,
        ],
        check=True,
    )
    print(f"rendered {output}", flush=True)


if __name__ == "__main__":
    Path("workspaces/direct11-render").mkdir(parents=True, exist_ok=True)
    configure_process()
    prepare_environment_runtime()
    maps = ("leap", "stairs", "rubble", "blocks", "indoor")
    for terrain in maps:
        capture(terrain)
    for terrain in maps:
        render(terrain)
