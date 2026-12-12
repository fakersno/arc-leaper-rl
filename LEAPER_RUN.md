# 跳跃者几何重建与行走策略

以下为初版慢走训练归档。当前默认快跑版见 [快跑与灵活转向记录](LEAPER_AGILITY_RUN.md)。

## 模型

外形依据 [ARC Raiders Wiki 的跳跃者资料图](https://arcraiders.wiki/wiki/Leaper)独立重建，参考了 Codex、装甲、裸露腿部和机身框架图片。没有使用或分发游戏原始网格与纹理。比例、尺寸、重量和运动学约束为建模估计，不能视为官方数据。

- 低悬球形机身、红色眼环、四条外张的反折腿、高膝部轮廓。
- 分段倒角装甲、膝部护盖、内侧杆件和波纹套、脚端缓冲球、眼部螺栓及下护环。
- 50 个视觉网格，共 29,432 个顶点；刚性部件通过层级节点随骨架运动。
- 四条腿各有 yaw / pitch / knee 三个受控关节，共 12 自由度，另有自由运动的根刚体。
- 估计质量 160 kg。MuJoCo 使用米、千克、弧度、Z 向上；GLB 已转换为标准 Y 向上。
- 仍与游戏的高精度网格、磨损材质和部分细小构件有差异。

模型文件：`data/leaper/leaper.glb`。物理骨架和碰撞体：`data/leaper/leaper.xml`。重建命令：

```powershell
.\.venv\Scripts\python.exe scripts/build_leaper.py
```

## 训练与控制

训练配置：`config/leaper/walk.yaml`；任务：`instantmimic.envs.leaper:Leaper-Walk-v0`。

控制采用程序化落脚轨迹、逆运动学参考和 PPO 学习的关节目标残差。策略读取本体状态、指令、步态相位和参考关节角，输出 12 维残差。它学习平衡和速度跟踪，并非从零学习步态节律。

机身只在回合重置时设置初始状态；行走过程中没有根节点位置/速度驱动、悬浮力或额外平衡力。动作通过带力矩限制的关节 PD 驱动物理模拟。

- seed 42，2048 个并行环境，每轮 24 步；策略 30 Hz，物理 120 Hz。
- 63 维观测，12 维动作，float32，CUDA Graph 和编译保持开启。
- TensorBoard 本地记录。正式运行：`logs/ppo/leaper/walk/2026-12-12_20-24-24_ppo_custom_leaper_walk_v1/`。
- 正式训练预算：最多 3000 轮或 900 秒纯训练时间。实际完成 3000 轮、147,456,000 个样本，约 383 秒纯训练时间；初始化另计。评估期间与训练存在短暂 GPU 共享，这不是性能基准。
- 训练奖励最高的检查点在第 2880 轮；独立控制评估选择第 3000 轮交付。

训练入口：

```powershell
. ./local-env.ps1
uv run --no-sync train --config-name leaper/walk
```

## 独立验收

固定 41 秒测试包含站立、0.5 m/s 行走、停止、0.9 m/s 快走、左右转弯、-0.35 m/s 倒退和最终停止。每段取末尾两秒，要求速度误差 < 0.25 m/s、转向误差 < 0.25 rad/s、平均绝对侧向速度 < 0.25 m/s、全段无跌倒；静止还要求平面速度 < 0.20 m/s。

| 控制器 / 检查点 | 全程前后速度 MAE (m/s) | 全程转向 MAE (rad/s) | 跌倒 | 分段验收 |
| --- | ---: | ---: | ---: | --- |
| 相同 IK、零学习残差 | 0.2950 | 0.1299 | 0 | 未通过快走、倒退 |
| 第 250 轮 | 0.0155 | 0.0421 | 0 | 通过 |
| 第 500 轮 | 0.0101 | 0.0336 | 0 | 通过 |
| 第 1000 轮 | 0.0087 | 0.0275 | 0 | 通过 |
| 训练奖励最高检查点 | 0.0069 | 0.0211 | 0 | 通过 |
| **第 3000 轮（交付）** | **0.0062** | **0.0208** | **0** | **通过** |

交付检查点另在 seed 19、73 的不同初始姿态/相位下，各执行 120 秒测试，包含连续行走 45 秒、长弧线、左右原地转向、倒退和停止。两次均全部通过、0 次跌倒。前后速度 MAE 分别为 0.0054、0.0050 m/s；转向 MAE 分别为 0.0170、0.0155 rad/s。

这是单次训练、固定测试序列和三个评估初始状态下的验证，不是多训练种子的泛化研究。已训练和验收范围是平地行走；跳跃攻击、复杂地形、断腿、外力推搡和 Unreal 接入不在本轮验证范围。

评估结果位于 `workspaces/leaper/evaluation/`、`final-heldout-seed19/` 和 `final-heldout-seed73/`。各目录保留 `evaluation.json`、完整时序 `trace.csv` 和 `replay.npz`。

## 使用

双击 **`play-leaper.cmd`**，或在项目目录运行：

```powershell
./play-leaper.ps1
```

点击回放窗口获取焦点：W/S 前进/倒退，A/D 左右转向，松键停止，R 重置，Esc 退出。默认检查点指针是 `workspaces/leaper/checkpoint.txt`。

运行固定测试：`./play-leaper.ps1 -Mode evaluate`。

## 导出与证据

`workspaces/leaper/delivery/` 包含：

- `leaper-walk.mp4`：交付策略真实物理回放，41 秒、960×720、30 fps，完整解码验证 1230 帧。
- `storyboard.jpg`：八个时刻的检查画面。
- `leaper-walk.glb`：同一回放的层级骨架动画，14 条动画通道，已抽样核对部件变换与物理骨架一致。
- `leaper_actor.ts`：包含观测归一化的 CPU TorchScript 策略。与原框架在全部 1230 个回放观测上的最大输出差异约 5.4e-7。
- `policy_spec.json`：输入顺序、关节顺序、单位、控制频率、PD 参数和源检查点哈希。
- `checkpoint_comparison.json`：候选检查点的完整控制评估。
- `result.json`：交付资产、检查点、验证和已知范围的结构化索引。

TorchScript 文件只包含归一化和策略网络；完整控制器还需要步态相位、IK 参考和关节 PD 物理。实现见 `src/instantmimic/envs/leaper/kernels.py`。

原生训练检查点保留在运行目录的 `checkpoints/agent_iter_3000.pt`，请同时保留 `run_bundle/`、项目源码和模型资产。不要把单独的原生 `.pt` 当成可独立运行的完整控制器。

两个物理资产测试通过：视觉网格移除前后动力学一致；零目标角模型能承重站立 10 秒。新增 Python 文件通过 Ruff 检查。
