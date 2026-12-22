"""Supervised gait pretraining. Only the teacher uses inverse kinematics."""

import mujoco
import torch
import warp as wp

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper import extreme_kernels as ek
from instantmimic.envs.leaper import extreme_v2
from instantmimic.envs.leaper import terrain_kernels as tk
from instantmimic.envs.leaper.arc_mechanical import arc_style_gait
from instantmimic.envs.leaper.posture import posture_inputs, posture_net


def examples(n, terrain):
    h, hx, hy, step = terrain

    def rand(k):
        return torch.rand(n, k, device="cuda") * 2 - 1

    q = torch.zeros(n, 19, device="cuda")
    q[:, :2] = rand(2) * torch.tensor([hx - 6, hy - 6], device="cuda")
    q[: n // 3, 0] = -256
    angle = rand(1)[:, 0] * torch.pi / 2
    q[:, 3] = angle.cos()
    q[:, 6] = angle.sin()
    state = torch.zeros(n, 8, device="cuda")
    obs = torch.zeros(n, 144, device="cuda")
    phase = torch.rand(n, device="cuda")
    cmd = rand(3) * torch.tensor([4.6, 0.7, 2.65], device="cuda")
    cmd[:, 0] += 2.75
    cmd[::5, 2] = 0
    cmd[::3, 1] = 0
    cmd[::12] = 0
    cmd[1::12, 0] = 0
    smooth = cmd * torch.tensor([0.85, 0.0, 0.5], device="cuda")
    target = torch.empty(n, 12, device="cuda")
    lift = torch.empty(n, 4, device="cuda")
    w = wp.from_torch
    geo = [hx, hy, step]
    wp.launch(tk.ground_kernel, n, inputs=[w(q), h, w(state), *geo])
    wp.launch(ek.observations, n, inputs=[w(q), h, w(state), w(obs), *geo])
    wp.launch(
        arc_style_gait,
        n,
        inputs=[
            w(cmd),
            w(phase),
            w(target),
            w(lift),
            0.0,
            0.7,
            0.38,
            0.20,
            0.4,
            1.6,
            0.65,
        ],
    )
    wp.launch(
        extreme_v2.reference,
        (n, 4),
        inputs=[w(q), w(smooth), w(target), w(lift), w(state), h, *geo],
    )
    return posture_inputs(phase, cmd, obs[:, 63:144]), target


if __name__ == "__main__":
    configure_process()
    prepare_environment_runtime()
    torch.manual_seed(5421)
    torch.set_float32_matmul_precision("high")
    wp.init()
    wp.set_device("cuda:0")
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    model = mujoco.MjModel.from_xml_path("data/leaper/terrain/endurance_atlas.xml")
    heights = torch.tensor(model.hfield_data, device="cuda").view(769, 2305) * float(
        model.hfield_size[0, 2]
    )
    geo = wp.from_torch(heights), 288.0, 96.0, 0.25
    net = posture_net().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    steps = 6000
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    valid, correct = examples(32768, geo)
    for i in range(steps):
        if i % 128 == 0:
            X, Y = examples(262144, geo)
        idx = torch.randint(len(X), (4096,), device="cuda")
        pred = net(X[idx])
        loss = torch.nn.functional.smooth_l1_loss(pred, Y[idx], beta=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (i + 1) % 500 == 0:
            err = (net(valid) - correct).abs().detach()
            print(i + 1, err.mean().item(), err[:10000].mean().item(), flush=True)
    torch.save(net.state_dict(), "data/leaper/posture_net.pt")
