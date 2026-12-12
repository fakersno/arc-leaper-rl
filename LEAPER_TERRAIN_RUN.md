# 跳跃者多地形生成与行走训练

> 此文记录旧版 1.2/1.8 m/s 地形策略。当前启动器已升级为 3/9 m/s 指令及九类地形热切换，使用说明与新版验证边界见 [LEAPER_EXTREME_RUN.md](LEAPER_EXTREME_RUN.md)。下文的训练和通过率均属于旧版。

已完成可重复生成的多地形系统、地形感知策略训练和独立穿越验收。地形版入口为 `play-leaper-terrain.cmd`；原平地快跑入口 `play-leaper.cmd` 保留。

## 使用和生成

双击 `play-leaper-terrain.cmd`，默认生成 seed 317 的台阶场景。点击回放窗口后：W/S 前进倒退，A/D 转向，Shift+W 加快，松键停止，R 重置，Esc 退出。默认目标速度 1.2 m/s，Shift 档 1.8 m/s；地形版有直行朝向辅助，仅输出转向指令。

在项目目录选择不同场景：

```powershell
./play-leaper-terrain.ps1 -Terrain ramps -Seed 911
./play-leaper-terrain.ps1 -Terrain rubble -Seed 2027 -Difficulty 0.8
./play-leaper-terrain.ps1 -Terrain blocks -Seed 317
```

可选类型：`flat`、`ramps`、`stairs`、`cross_slope`、`rubble`、`blocks`、`ridges`、`pits`。单场景难度为大于 0、不超过 1 的比例。

只生成资产，不启动训练或回放：

```powershell
. ./local-env.ps1
uv run --no-sync python scripts/build_leaper_terrain.py --kind rubble --seed 2027 --difficulty 0.8 --output data/leaper/terrain/my_rubble.xml
uv run --no-sync python scripts/build_leaper_terrain.py --kind atlas --seed 42
```

每次生成 XML 物理模型、二进制高度场 `.bin`、高度数组 `.npz` 和参数 `.json`。种子固定时可重建同一场景；独立测试场景还会改变坡道长度、台阶水平尺度等参数。

## 地形范围

训练场是 192×72 米的图集，8 种类型×3 档难度，每块 24×24 米。内部拼块带有平滑接合区。地形采用 0.25 米网格的三角高度场，感知与实际碰撞表面使用相同三角划分。

| 类型 | 最高档参数 |
| --- | --- |
| 平地 | 用于平地运动回归 |
| 上/下坡 | 主通行带纵坡 15° |
| 台阶 | 18 cm 高，名义踏面 75 cm，上下行 |
| 侧坡 | 主通行带横坡 12° |
| 碎石形起伏 | 随机平滑起伏幅度 ±25 cm |
| 散落块体 | 最高 30 cm 的固定块体 |
| 沟脊 | 主脊高 30 cm，叠加 8 cm 横向波动 |
| 凹坑 | 最深 30 cm |

高度场表示单层可行走表面；台阶立面通过网格宽度内的陡面近似。能力结论适用于本轮通行路线和参数，不能扩大为任意地形均可通过。碎石和块体是固定地形，不是会滚动的刚体。

## 控制与训练

新任务 `Leaper-Terrain-v0` 使用 `config/leaper/terrain.yaml`。模型骨架、尺寸、质量和驱动力保持原跳跃者设置。

- 观测由 63 维扩展至 144 维：增加朝向对齐的 9×9 局部高度观测，间距 0.75 米。
- 原本绝对高度改为相对脚下平均地面高度，奖励和跌倒判断也采用相对高度。
- 落脚参考会采样地形、调整腿部 IK，并在摆腿阶段检查前方台阶高度；PPO 学习关节目标残差以平衡和跟踪指令。
- 根节点只在回合重置时设置状态；行走中没有根节点位置/速度驱动、额外悬浮力或回放加速。
- 地形版从已有快跑策略做 `policy_init`，保留策略、前导观测归一化，扩展新观测输入；优化器和价值输出重新初始化。
- 1024 个并行环境，策略 30 Hz、物理 120 Hz，每轮 24 步；float32、CUDA Graph 和编译均保留，使用本地 TensorBoard。
- 前 500 轮低难度，500–1000 轮混合前两档，1000 轮后混合全部三档。粗糙地形训练速度最高 1.8 m/s，平地区域同时保留较高速指令。

正式运行：`logs/ppo/leaper/terrain/2026-12-12_21-09-36_ppo_custom_terrain_curriculum_v1/`。预算上限 4000 轮或 1800 秒纯训练时间；实际完成 4000 轮、98,304,000 个新样本、约 674.4 秒纯训练时间，初始化另计。训练和评估曾短暂共享 GPU，耗时不作性能基准。

交付选用经过完整穿越验证的第 2500 轮检查点，该检查点包含本轮 61,440,000 个新样本。训练奖励最高的是第 3600 轮，另做了坡道、台阶和块体检查；训练奖励不作为不同难度下唯一的选择依据。

## 独立穿越验收

每个场景从 x=-9 米开始，站立 1.5 秒，按目标速度穿越约 18 米，再停止 2 秒。导航器面向前方目标点 `(12,0)`，仅生成转向指令；它不直接控制关节或设置机身状态。

通过条件：无跌倒、无地图边缘/时间截断、无碰撞缓存溢出；向前进度至少 15 米，平均前进速度误差 <0.45 m/s，最大横向偏移 <2.5 米，最后一秒平均平面速度 <0.25 m/s。这样不会把站在原地或从侧面避开主要障碍算作通过。

- 16 个独立案例：8 类地形×seed 317/911，形状参数不同于训练图集，目标速度 1.2 m/s，全部通过。
- 3 个精确边界案例：seed 1201，15° 纵坡、12° 侧坡、18 cm 台阶，1.2 m/s，全部通过。
- 4 个较快案例：seed 2223 的坡道、台阶、碎石形起伏和块体，1.8 m/s，全部通过。

**交付策略共 23 个案例、405.5 秒物理运行，0 次跌倒，全部通过。** 原始轨迹保留在 `workspaces/leaper/terrain/release-heldout/`、`release-limits/` 和 `fast-check/`。

早期开放环直行检查出现累积偏航；最终路线测试明确使用上述目标点导航，而非宣称策略自行完成长距离导航。该系统是单个训练种子的原型验证，不是多训练种子的泛化研究。

求解器到达固定迭代预算的标志单独记录为 `solver_iteration_limit_bits`；它与接触、宽相、窄相或高度场缓存溢出区分。所有交付案例的碰撞缓存溢出均为零。

## 复现与导出

```powershell
. ./local-env.ps1
uv run --no-sync train --config-name leaper/terrain
uv run --no-sync python play_leaper_terrain.py --checkpoint logs/ppo/leaper/terrain/2026-12-12_21-09-36_ppo_custom_terrain_curriculum_v1/checkpoints/agent_iter_2500.pt --seeds 317 911
```

地形版检查点指针是 `workspaces/leaper/terrain/checkpoint.txt`，独立于快跑版指针。

`workspaces/leaper/terrain/delivery/` 包含：

- `terrain-demo.mp4`：8 类地形的实际物理回放，64 秒、30 fps，完整解码验证 1920 帧，播放速度 1 倍。
- `terrain-storyboard.jpg`：各类地形的检查画面。
- `leaper_actor.ts`：包含归一化的 144 输入、12 输出 CPU TorchScript 策略，已逐样本核对原框架输出。
- `policy_spec.json`：观测顺序、地形感知约定、控制参数、原检查点哈希。
- `result.json`：完整评估、地形参数、训练记录、资产哈希和验证索引。

TorchScript 文件仍需配合地形高度采样、落脚参考和关节 PD 执行；它不包含导航器或物理引擎。

五项资产与几何测试通过，包含感知采样与真实碰撞射线一致性、种子可重建、未见碎石差异、拼块边界接合和原模型动力学检查。新增与修改的 Python 文件通过 Ruff 检查。
