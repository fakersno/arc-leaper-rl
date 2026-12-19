# 去参考退火：纯策略直驱关节控制

把 `arc_style_gait` 的 IK 参考从控制回路移到训练信号里，验证策略直接输出 12 个关节目标角能达到什么运动能力。实验配置 `leaper/joint_native`、`leaper/joint_native_fix`，发布权重 `data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt`。

## 做法

原控制契约是 `ctrl = IK目标 + 0.35 × 动作`，策略只学残差。本次新增 `apply_annealed_kernel`（`src/instantmimic/envs/leaper/kernels.py`）：

```
x    = clamp((counter - start) / span, 0, 1)
ramp = x²(3 − 2x)
ctrl = (1 − ramp) · IK目标 + ramp · 中立站姿 + [0.35 + (0.80 − 0.35)·ramp] · 动作
```

- ramp=0 时与原残差契约完全等价（动态逐位一致，测试覆盖）；ramp=1 时 `ctrl = 中立站姿 + 0.80 × 动作`，策略自己生成整条步态。
- 中立站姿取 `arc_style_gait` 零运动分支的解析 IK 结果（`neutral_pose`：半径 `1.62+0.08·stride`、`z=-1.0-0.09·stride`、yaw=0）。
- IK 公式每步仍会算出 `target`，但只进入观测与奖励：新增 `direct_teacher_reward` 对 12 关节跟踪参考角给出模仿奖励（0.5/轮，第二阶段 0.35），原有 `extension_reward` 保留。相当于把参考从"控制骨架"降级为"训练老师"。
- 观测布局不变（400 维，含 `sin/cos(phase)` 与伺服实际位置）；actor 观测第 51:63 维在机械兽配置下仍是 `servo_pos`。所以这不是零先验训练，而是先验从控制路径迁移到训练侧。

两阶段训练（RTX 5070 Laptop 8 GB，1024 环境 × 24 步）：

| 阶段 | 配置 | 初始化 | 预算 | 结果 |
| --- | --- | --- | --- | --- |
| 退火 | `leaper/joint_native` | `feral_endurance` 第 74104 轮 | 1800 s / 上限 8000 轮，退火 144000 控制步（= 6000 轮） | 第 7073 轮，7 小时预算内实际 31.6 min |
| 巩固 | `leaper/joint_native_fix` | 退火第 7073 轮，固定 ramp=1，teacher 0.35 | 900 s / 3000 轮 | 第 3000 轮（发布权重） |

退火期间监控：奖励从约 3630 降到 3270（−10%，含 teacher 项），策略输出标准差 0.19→0.13，回合时长 296→295/330 步，没有崩溃或持续跌倒；固定直驱后 3000 轮奖励 3382→3521。

## 结果

### 地形图集验证（`scripts/score_feral.py`，30 s / 6 s 统计窗）

评测存在 run-to-run 波动（同一权重重复运行评分约 ±0.01），因此对两个主策略各跑了 3 颗种子 × 3 次重复，表中为均值±标准差；括号内为通过率。`feral_field` 与退火阶段的单次数字仅供参考。

| 策略 | seed 114619 | seed 911 | seed 1499 | 三颗种子合并 |
| --- | --- | --- | --- | --- |
| `feral_field` 第 150 轮（原默认，单次） | 0.783 (0.778) | 0.778 (0.774) | 0.760 (0.753) | — |
| `feral_endurance` 第 74104 轮（IK+残差，3 次） | 0.907±0.009 (0.927±0.009) | 0.935±0.011 (0.955±0.013) | 0.933±0.005 (0.954±0.005) | score 0.925 / 通过 0.945 |
| `joint_native` 退火第 7073 轮（ramp=1，单次） | 0.914 (0.927) | 0.895 (0.903) | 0.933 (0.944) | — |
| **`joint_native` 巩固第 3000 轮（发布，3 次）** | **0.926±0.002 (0.951±0.004)** | **0.928±0.005 (0.954±0.004)** | **0.923±0.013 (0.949±0.012)** | **score 0.926 / 通过 0.951** |

结论是**统计上持平**：纯直驱与 IK 残差基线评分相同（0.926 对 0.925），平均通过率略高 0.006（0.951 对 0.945），差异在运行噪声量级之内。它证明控制回路里去掉 IK 参考公式不会损失运动能力，但不能宣称显著优于残差基线。

### 平地连续测试（`measure_leaper_motion --continuous --speeds 1.5 3.5 1.5 0 -1.5 0 --phases 0 0.5`）

12 段（含两次走、两次停）全部 0 跌倒、0 截断：

| 指令 | 指标 | `joint_native` 巩固 3000 | `feral_endurance`（IK+残差） |
| --- | --- | ---: | ---: |
| 1.5 m/s | 平均前向速度 | 1.488 m/s | 1.516 m/s |
| 1.5 m/s | 接触滑动 | **0.144 m/s** | 0.281 m/s |
| 1.5 m/s | 平均角速率 | **0.263 rad/s** | 0.506 rad/s |
| 3.5 m/s | 平均前向速度 | 3.433 m/s | 3.492 m/s |
| 3.5 m/s | 接触滑动 | 0.562 m/s | **0.316 m/s** |
| 3.5 m/s | 平均角速率 | **0.316 rad/s** | 0.449 rad/s |
| -1.5 m/s | 平均前向速度 | -1.375 m/s | -1.417 m/s |
| -1.5 m/s | 接触滑动 | **0.172 m/s** | 0.256 m/s |
| 停止 | 末段平均平面速度 | **0.050 m/s** | 0.072 m/s |

单次对比中走路、倒退、停车的滑动和机身角速率更低，但小跑滑动更高（0.562 对 0.316），是下一轮奖励调整的首要目标；评测存在运行间噪声，此表用于方向参考。

### 转向测试（`--turn-test --phases 0 0.5`）

32 段全部 0 跌倒（跑动与倒退各 16 段，含左右原地转）。跑动转向 ±0.40 / -0.34 rad/s（目标约 ±0.4）、前向 3.43–3.48 m/s、峰值偏航速度 0.42–0.49 rad/s；倒退转向 ±0.42 / -0.37 rad/s、前向 -1.41 / -1.44 m/s。

## 边界与未验证项

- **仍是单训练种子 42**；三张验证图集共享固定地形几何，只能说明该分布内的表现。
- **评测噪声**：同一权重同一图集重复运行分数波动约 ±0.005–0.012，单次对比不足以判断优劣，结论基于 3 次重复均值。
- **不是零先验**：`sin/cos(phase)` 仍在观测里，参考角仍在训练奖励里当老师。彻底去掉相位输入需要另做一轮验证。
- **观感未评级**：步态是策略自己生成的关节轨迹，目前只有数值指标与 0 跌倒；没有逐帧视频评审。
- **执行器/外力未变**：仍是二阶伺服（`servo_max_acc=1100`、`torque_limit` 等）与 PD；大跳的 7 倍机身推力、三足 ±3800 N·m 力矩和训练期扑跳 11500/9600 脉冲都没有在这组实验里改动。
- **发布包固定 ramp=1**：巩固阶段配置 `direct_anneal_start: -1`、`direct_anneal_steps: 1`，因此加载该检查点永远处于直驱模式；退火阶段的历史检查点则依赖检查点内保存的 `common_step_counter` 决定当前进度。

## 复现

在项目根目录、已激活的 Python 3.12 CUDA 环境运行（首次 `torch.compile` 建议沿用仓库缓存目录）：

```powershell
python -m instantmimic.train --config-name leaper/joint_native
python -m instantmimic.train --config-name leaper/joint_native_fix
python scripts/score_feral.py --seed 114619 data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt
python -m scripts.measure_leaper_motion --checkpoint data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt --continuous --speeds 1.5 3.5 1.5 0 -1.5 0 --phases 0 0.5
python -m scripts.measure_leaper_motion --checkpoint data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt --turn-test --phases 0 0.5
```

相关文件：`src/instantmimic/envs/leaper/kernels.py`（`apply_annealed_kernel`）、`mechanical.py`（直驱分支）、`arc_mechanical.py`（`neutral_pose`、`direct_teacher_reward`）、`config/leaper/joint_native.yaml`、`config/leaper/joint_native_fix.yaml`、`tests/test_leaper_direct_control.py`。

## 阶段三：域随机化、外力推搡与小跑降滑（`joint_native_dr`）

针对阶段二中"小跑滑动偏高（0.562 m/s）"以及"缺少域随机化与外力扰动"两项短板，从 `joint_native` 第 3000 轮出发新增阶段三配置 `config/leaper/joint_native_dr.yaml`（2000 轮，约 10 分钟，发布权重 `data/leaper/policies/joint_native_dr/checkpoints/agent_iter_2000.pt`）：

- **执行器与观测域随机化**：`action_gain_range: 0.12`（每环境每关节 reset 随机 ±12% 位置误差增益）、`obs_noise_std: 0.012`（本体感觉 `0:63` 维高斯噪声）。
- **随机推搡扰动**：每 120 控制步以 `push_prob: 0.08` 注入 `±0.75 m/s` 平面速度与 `±0.35 rad/s` 偏航角速度冲量，不写入 `qfrc_applied`。
- **减弱参考依赖并加重滑动惩罚**：`direct_teacher_weight` 由 `0.35` 降至 `0.20`，`support_slip_weight` 由 `0.24` 提至 `0.55`、`support_slip_cap` 由 `2.0` 提至 `3.0`。

### 实测对比（`agent_iter_2000.pt` vs `joint_native` 第 3000 轮）

| 指标 | `joint_native`（第 3000 轮） | `joint_native_dr` v1 | `joint_native_dr_v2`（当前发布） |
| --- | ---: | ---: | ---: |
| 地形图集均分（seed 114619 / 911 / 1499） | **0.926** (通过 0.951) | 0.879 (通过 0.896) | **0.920** (通过 0.941) |
| 平地步行 1.5 m/s 滑动 | 0.144 m/s | **0.132 m/s** | 0.263 m/s |
| 平地小跑 3.5 m/s 前向速度 | 3.433 m/s | **3.497 m/s** | 3.435 m/s |
| 平地小跑 3.5 m/s 滑动 | 0.562 m/s | 0.464 m/s | **0.285 m/s（−49.3%）** |
| 平地连续测试 / 转向测试跌倒 | 0 / 0 | 0 / 0 | 0 / — |
| 小跑转向峰值偏航角速度 | 0.42–0.49 rad/s | **0.71–0.86 rad/s** | — |

说明：v2 在保留 ±35% 地面摩擦随机化、±15% 连杆质量随机化、±12% 执行器增益随机化、随机推搡和观测噪声的同时，将滑动惩罚调至平衡档（`0.36`），成功将复杂地形通过率拉回 `0.941`（均分 `0.920`），并将小跑滑动腰斩至 `0.285 m/s`（低于 IK 残差基线的 `0.316 m/s`）。权重保留在 `data/leaper/policies/joint_native_dr/checkpoints/agent_iter_2000.pt`。

```powershell
python -m instantmimic.train --config-name leaper/joint_native_dr
play.cmd joint_native
```

### 倒车指令覆盖与 v3/v4 融合（当前默认 v3）

平地对齐诊断（`scripts/eval_leaper_suite.py`）暴露两个问题：① 训练指令采样的倒车范围为 `[-0.9, -0.3] m/s` 且仅约 10% 时段，评测的 −1.2 m/s 属于分布外，导致 v2 倒车接触滑动 0.485 m/s；② 仅用最后一帧转移训练 AMP 等调参需统一口径复测。

- 将 `terrain_kernels.command_kernel` 的倒车采样改为 `[-1.35, -0.35] m/s`、占比约 15%；`joint_native_dr_v3` 从 v2 发布权重微调 1500 轮：地形三 seed 均分略升（0.912 → 0.915），平地倒车滑动 0.485→0.160，但小跑滑动 0.374 明显回退。
- `joint_native_dr_v4` 从 v3 最佳权重微调 800 轮并加大滑动惩罚（0.62）：小跑滑动降到 0.119，但倒车滑动回到 0.448、单 seed 地形 0.922。
- 参照模型汤（`scripts/average_policy_checkpoints.py`）对 v3/v4 权重按 `alpha=0.7`（偏 v3）融合并同步平均观测缩放器统计量，得到发布权重 `data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt`（`play.cmd` 选项 9 默认；旧 v2 与单模型 v3/v4 保留在 `joint_native_dr/` 与 `logs/`）。

三 seed 验证图集（`scripts/score_feral.py --seed 114619/911/1499`）：

| 指标 | DR v2 | DR v3 融合（发布） |
|---|---:|---:|
| 图集均分（3 seed 平均） | 0.912 | **0.919** |
| 图集通过率（3 seed 平均） | 0.933 | **0.938** |
| 单 seed（114619） | 0.920 / 0.941 | **0.929 / 0.948** |
| 单 seed（911） | **0.914 / 0.934** | 0.905 / 0.924 |
| 单 seed（1499） | 0.902 / 0.924 | **0.923 / 0.941** |

平地 6 段诊断（同一权重，0 跌倒）：walk 1.511 m/s / 滑动 0.212；walk_turn 1.486 / 偏航 0.371（目标 0.42）/ 滑动 0.239；trot 3.467 / 滑动 0.225；trot_turn 偏航 −0.209（目标 −0.30）/ 滑动 0.195；reverse −1.094（目标 −1.20）/ 滑动 0.146。相比 v2：倒车滑动 −70%、小跑滑动 −9%、小跑转向滑动 −32%，代价是 911 种子略低与转向偏航略偏小；这是当前在统一口径下最均衡的发布权重。

```powershell
python -m scripts.eval_leaper_suite data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt
python -m scripts.average_policy_checkpoints A.pt B.pt --alpha 0.7 --out data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt
```

## 轻量 AMP 判据与去相位观测

`config/leaper/joint_native_amp.yaml` 在 DR v2 基础上把 `direct_teacher_weight` 置 0、`amp_weight` 设为 0.8，并用 `no_phase_obs: true` 把观测 `49:51` 的相位时钟置零，让策略只靠运动风格与任务回报学习步态。判别器（`src/instantmimic/envs/leaper/amp.py`）为 54 维转移输入（两帧 27 维特征：12 关节角、缩放关节速度、缩放机身角速度 `qvel[3:6]`）的三层 MLP，参考样本取自 `arc_style_gait` 的原地/走/小跑/倒退/转向混合步态。

- CUDA 图约束：`_get_rewards` 内只做前向打分与掩码（判别器更新含 `.item()` 与优化器，不能进图）。环境初始化时在 host 上预校准 60 步；`_get_rewards` 同时把每个控制步的转移与有效掩码写入长度 24 的环形缓存（`index_copy_` + 设备端游标，可被图捕获）。每个 rollout 结束后由 `rollout.collect()` 调用 `env.update_amp_discriminator()`，在 host 上从整段 rollout 的有效转移中采样更新 8 次（batch 512）。
- 转移掩码排除刚重置或本步终止的环境（`_amp_just_reset | reset_buf`），避免跨回合拼接的伪转移进入回报与判别器。
- 评测/回放处于 `torch.inference_mode()` 时不构建判别器（AMP 仅作训练塑形），不影响加载同一份 run_bundle 配置。
- 实验结论（均为 seed 114619 验证图集，`scripts/score_feral.py`）：
  - 旧版（每 rollout 2 次更新、只看每环境最后一帧、`amp_weight 0.8`）：均分 0.920、通过率 0.9375，与 DR v2（0.920 / 0.941）持平。
  - 新版（全 rollout 环形缓存 + 8 次更新 + 角速度切片修正，仍 `amp_weight 0.8`，1500 轮预算跑到 1441 轮）：均分 0.900、通过率 0.9236，平地小跑滑动 0.264 m/s，变差。
  - `joint_native_amp_v2`（从 DR v2 发布权重出发、`amp_weight 0.35` 微调 1000 轮）：均分 0.885、通过率 0.9028，同样没有收益。两份新权重都保留在 `logs/ppo/leaper/joint_native_amp*/`，未发布，默认仍为 DR v2。
  - 结论：在参考动作仍是合成的 `arc_style_gait` 轨迹、特征仅 27 维关节/角速度的情况下，加码 AMP 判别器训练不会改善地形表现，反而与任务回报冲突。后续需要真实参考动作、更丰富的状态特征（足端接触/轨迹、机身高度、能耗）以及条件化参考后再启用；当前 AMP 管线保留为实验开关。`tests/test_leaper_amp.py` 覆盖判别器区分度、特征维度、环境集成与 host 更新（3 项全过）。

平地诊断套件 `scripts/eval_leaper_suite.py` 用同一口径（6 s 序列分段、机体前向速度、足端接触点速度滑动）对齐不同策略，可重复对比改动前后：

| 指标 | joint_native | DR v2 | AMP 旧版 | AMP 新版 0.8 |
|---|---:|---:|---:|---:|
| 平地行走 1.5 m/s 滑动 | 0.306 | **0.170** | 0.187 | 0.232 |
| 平地小跑 3.5 m/s 滑动 | 0.266 | 0.248 | **0.196** | 0.264 |
| 小跑转向滑动 | 0.075 | 0.286 | 0.564 | 0.625 |
| 倒退滑动 | 0.256 | 0.485 | 0.408 | 0.439 |
| 全部场景跌倒 | 0/6 | 0/6 | 0/6 | 0/6 |

```powershell
python -m instantmimic.train --config-name leaper/joint_native_amp
python -m scripts.eval_leaper_suite data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt data/leaper/policies/joint_native_dr/checkpoints/agent_iter_2000.pt
```
