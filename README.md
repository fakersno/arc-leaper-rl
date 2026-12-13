# ARC Leaper RL

**参考 ARC Raiders 跳跃者（Leaper）的个人机器学习与物理角色控制项目。**

我在这个项目中探索如何将程序化角色建模、地形感知运动控制和强化学习结合，让四足机械角色在物理仿真中前进、冲刺、转向和停止。项目基于 **InstantMimic、MuJoCo Warp 与 PyTorch** 二次开发。

维护者：[fakersno](https://github.com/fakersno) · [技术文档](LEAPER_TECHNICAL_REPORT.md) · [运行说明](LEAPER_TRIPOD_RL.md) · [最新验收数据](data/leaper/policies/tripod/)

![程序化重建的 Leaper 模型](media/images/leaper-model.png)

## 最新训练效果与演示

完整机体使用 Contact 与 Steering 策略，行走目标 1.5 m/s，跑动 3.5 m/s，混合地形跑动 3.0 m/s。任意单腿损伤后，专用三足策略结合地形适配和限幅辅助力矩继续运动。

[![最新三足混合地形演示](media/images/tripod-latest.jpg)](media/videos/tripod-latest.mp4)

[观看最新演示](media/videos/tripod-latest.mp4) · [自由试玩](play-walk-run.cmd) · [断腿演示](play-tripod.cmd)

视频来自当前物理试玩程序，展示起步、右后腿损伤、三足前进与转向。

| 测试 | 最新结果 |
| --- | --- |
| 三足行走 / 跑动实测 | 1.03 / 2.06 m/s |
| 九类地形、三个种子、四种断腿位置 | 540 次测试，515 次达到速度和转向误差目标，零翻倒 |
| 连续走跑和转向 | 108 组，零翻倒，2 组停车滑动偏大 |
| 自动化回归 | 38 项通过 |

凸脊和方块仍有降速与脚滑。部分固定地形在不同种子下重复，测试不能推断为任意地形稳定通过。

[断腿训练与逐项数据](LEAPER_TRIPOD_RL.md) · [转向训练](LEAPER_STEERING.md) · [走跑训练](LEAPER_CONTACT.md)

旧演示保留在[素材档案](media/README.md)，9 m/s 为历史 V4 数据。

## 项目内容

- **角色建模**：程序化重建四条 yaw / pitch / knee 腿链，共 12 个受控关节；视觉网格与简化碰撞分离，并验证站立和动力学一致性。
- **混合运动控制**：足端参考与地形适配 IK 提供基础动作，PPO 学习关节目标残差，PD 执行器与接触求解产生机身运动。
- **地形感知**：144 维策略输入包含 9×9 局部高度扫描，结合坡面参考坐标系、水平速度反馈与静止控制规则。
- **并行训练与验证**：扩展 1024 环境的训练任务、独立穿越评估、轨迹记录、模型选择和 TorchScript 导出验证。
- **实时演示**：物理 120 Hz、策略 30 Hz、显示目标 60 Hz；独立时钟、显示插值、分块地形 LOD、场景预热与运行时地形切换。

底层 PPO、GPU rollout、CUDA Graph 和通用训练框架来自 InstantMimic；本项目不将这些上游能力描述为从零原创。个人项目扩展与来源记录见 [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md)。

## 默认走跑模型

双击 [play-walk-run.cmd](play-walk-run.cmd) 从平地开始。W 和 Shift+W 分别使用 1.5 和 3.5 m/s。混合地形跑速目标为 3.0 m/s。直行使用 Contact 第 80 轮权重，按 A/D 后渐进混入 Steering 第 240 轮权重。松开后平滑退出转向，再保持当前朝向。[转向实测](LEAPER_STEERING.md)和[上一版走跑对照](LEAPER_CONTACT.md)。以下地形统计仅适用于原 V4。

## 原 V4 结果与边界

| 指标 | 原 V4 模型实测 |
| --- | --- |
| 平地普通速度 | 约 **2.94 m/s**，目标 3 m/s |
| 平地冲刺速度 | 约 **8.98～9.00 m/s**，目标 9 m/s |
| 最高难度普通档 | 18 项中 17 项无跌倒；严格综合通过 12 项 |
| 最高难度冲刺档 | 严格综合通过 3/18 项，共 10 次跌倒 |
| 交互显示 | RTX 5070 Laptop、960×720，短时独立复测 **59.98 FPS** |
| 帧间隔 p95 / p99 | 17.06 ms / 19.56 ms |
| 导出策略一致性 | 与原生推理最大绝对输出误差约 1.19e-6 |

无跌倒不等于严格通过：验收还检查速度、进度、侧向偏移和停止状态。**当前是研究原型，尚未实现任意地形稳定 9 m/s 冲刺。** 未完成真实机器人部署、视觉感知、自主路径规划、跳跃 / 战斗能力或游戏引擎集成。

性能数据对应没有并发游戏负载的 12 秒短时测试；60 FPS 是交互显示指标，不是训练吞吐，录像以 30 FPS 保存。详见[完整技术报告](LEAPER_TECHNICAL_REPORT.md)与[性能记录](data/leaper/policies/extreme_v4/runtime_profile.json)。

## 地形系统

![九类复杂地形的几何预览](media/images/terrain-catalog.png)

九类地形包括平地、坡道、台阶、侧坡、碎石形起伏、障碍块、沟脊、凹坑和混合地形。地图为 256×128 m，碰撞与感知使用 0.25 m 网格，支持固定种子重建及难度配置。

最高档生成参数包括 30° 纵坡、25° 局部侧坡、40 cm 台阶和 60 cm 障碍 / 凹坑。它们是生成范围，不代表已经通过对应运动能力验收。高度场为固定单层表面，不表示洞穴或重叠道路；块体不会独立滚动。远景使用 1 m 显示网格，物理和策略观测仍保持 0.25 m 分辨率。

## 快速运行

交互演示已在 **Windows + NVIDIA CUDA GPU** 上验证，Python 要求为 3.12。需要 uv、兼容的 NVIDIA 驱动和可用的 OpenGL 显示环境。

```powershell
git clone https://github.com/fakersno/arc-leaper-rl.git
cd arc-leaper-rl
uv python install 3.12
uv sync --locked --python 3.12
./play-leaper-terrain.ps1 -Terrain mixed -Seed 317 -Difficulty 1.0
```

也可双击 `play-leaper-terrain.cmd`。首次启动会预加载场景，测试机器约需 13 秒。

| 按键 | 操作 |
| --- | --- |
| W / S | 前进 / 倒退，目标 1.5 m/s |
| Shift + W | 向前小跑，混合地形目标 3.0 m/s，其他地形 3.5 m/s |
| A / D | 转向 |
| Z / X / C / V | 移除左前、右前、左后或右后腿，R 重置恢复 |
| 1～9 | 切换地形并回到对应起点 |
| R / Esc | 重置 / 退出 |

正式检查点、冻结配置、模型依赖、导出策略和验收数据位于 [data/leaper/policies/extreme_v4](data/leaper/policies/extreme_v4)。回放不依赖作者机器的日志目录；重新训练仍需按文档准备阶段性初始化模型，不承诺一条命令从零复现训练历史。

## 三足移动

双击 [play-tripod.cmd](play-tripod.cmd) 从平地开始演示。跑动 2 秒后移除左前腿，随后三足前进、左转，7 秒后交还控制。按移动键可提前接管。普通试玩时也可以在运动中按 Z、X、C、V 任一键。每次只移除一条腿，切换地图或按 R 恢复完整机体。三足状态的行走、跑动和倒退目标分别为 1.05、2.10 和 -0.90 m/s。可运行 `play-tripod.cmd --kind ridges --tripod-demo rr` 体验连续凸脊上的右后腿损伤。

断腿后切换至九关节 CPU MuJoCo 模型，保留机身与剩余关节的位姿和速度。首次编译可能短暂停顿。专用策略根据缺腿位置、速度误差和地形调整步态，辅助力矩每轴限制在 ±3800 N·m，平移由足地接触产生。

[训练报告及复测命令](LEAPER_TRIPOD_RL.md)记录了九类地形、三个种子、四种缺腿位置的结果。540 次单项测试有 515 次达到速度与转向误差目标，108 次连续测试均未翻倒。凸脊与方块仍可能造成滑移和降速。旧版固定三足控制器保留用于对照。

## 文档与验证

- [V4 历史技术架构与训练方法](LEAPER_TECHNICAL_REPORT.md)
- [当前运行方式、评估和限制](LEAPER_EXTREME_RUN.md)
- [早期地形训练记录](LEAPER_TERRAIN_RUN.md)
- [早期快跑训练记录](LEAPER_AGILITY_RUN.md)
- [保留的上游 README](UPSTREAM_README.md)

```powershell
uv run --no-sync pytest tests/test_leaper_model.py tests/test_leaper_terrain.py tests/test_leaper_live.py -q
uv run --no-sync python scripts/validate_project_release.py
```

主要代码位于 `src/instantmimic/envs/leaper/`、`config/leaper/`、`play_leaper_live.py` 和 `src/instantmimic/rendering/leaper_lod.py`。内部保留 `instantmimic` 包名以兼容上游训练栈。

## 致谢与许可

本仓库是个人项目的独立仓库，基于 [InstantMimic](https://github.com/Scripter36/InstantMimic) 二次开发，保留其 Apache-2.0 许可、版权和第三方声明。详见 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。附带的其他上游模型 / 数据适用其各自来源声明。

ARC Raiders / Leaper 仅作为外观灵感来源。本项目非官方、无关联或背书；展示网格由程序生成，不分发从游戏提取的官方模型、纹理或游戏截图。
