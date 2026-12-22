# ARC Leaper RL

用强化学习驱动的四足机械角色。**11 号**从随机参数开始训练，同一个策略每秒 30 次控制 12 个关节，在 120 Hz 物理仿真中完成行走、冲刺与转向。

### 05　碎石地 · 加速冲刺

![11 号在碎石地加速，青色点云显示地表起伏](media/images/direct11-rubble.gif)

### 06　方块地 · 连续跨步

![11 号在方块地形连续调整落脚点](media/images/direct11-blocks.gif)

### 10　室内隧道 · 穿行

![11 号穿行室内隧道，点云显示地面和墙壁](media/images/direct11-indoor.gif)

青色点为仿真射线的命中位置，仅用于显示。11 号通过 9 × 9 高度网格感知地形，平地冲刺实测 **5.24 m/s**。[九地形实测数据](docs/direct11-comparison.csv) · [训练记录](data/leaper/policies/direct11/training.json)

## 试玩

Windows · NVIDIA CUDA · OpenGL · [uv](https://github.com/astral-sh/uv)

```powershell
uv sync --locked --python 3.12
.\play.cmd direct11
```

双击 `play.cmd` 选 **11**。`WASD` 移动与转向，`Shift` 冲刺，`空格` 触发独立跳跃技能，`1–9` 切换室外地形，`0` 进入室内，`P` 切换点云，`R` 重置。

个人项目，灵感来自 ARC Raiders。基于 InstantMimic、MuJoCo Warp 和 PyTorch 开发。[项目来源](SOURCE_PROVENANCE.md) · [许可证](LICENSE)
