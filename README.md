# ARC Leaper RL

**参考 ARC Raiders 跳跃者（Leaper）的个人机器学习与物理角色控制项目。**

我在这个项目中探索如何将程序化角色建模、地形感知运动控制和强化学习结合，让四足机械角色在物理仿真中前进、冲刺、转向和停止。项目基于 **InstantMimic、MuJoCo Warp 与 PyTorch** 二次开发。

维护者：[fakersno](https://github.com/fakersno) · [技术文档](LEAPER_TECHNICAL_REPORT.md) · [运行说明](LEAPER_EXTREME_RUN.md) · [验收数据](data/leaper/policies/extreme_v4/result.json)

![程序化重建的 Leaper 模型](media/images/leaper-model.png)

## 训练效果

### 当前 V4：普通行进、冲刺与地形穿越

![当前模型冲刺预览](media/images/current-sprint-preview.gif)

[![点击打开当前模型演示视频](media/images/current-v4-storyboard.jpg)](media/videos/current-v4-demo.mp4)

**[打开 / 下载完整 MP4](media/videos/current-v4-demo.mp4)** — 25 秒、30 FPS、物理时间 1 倍速。包含普通行进、冲刺、坡道、碎石形起伏和混合地形，画面显示目标速度与实际物理速度。

视频选取代表性通过片段，不能代替完整验收；最高难度下的失败案例也保留在仓库的验收数据中。页面内提供 GIF 预览，完整 MP4 通过缩略图或链接打开。

### 早期训练迭代

| 展示 | 版本说明 |
| --- | --- |
| [![早期快跑与转向](media/images/legacy-agility-storyboard.jpg)](media/videos/legacy-agility-4p5mps.mp4) | [53 秒快跑与转向录像](media/videos/legacy-agility-4p5mps.mp4)：早期平地策略，最高目标 4.5 m/s，包含转向、倒退和停止；不是当前 9 m/s 版本 |
| [![早期多地形训练](media/images/legacy-terrain-storyboard.jpg)](media/videos/legacy-terrain-1p2mps.mp4) | [64 秒多地形录像](media/videos/legacy-terrain-1p2mps.mp4)：早期八类地形策略，目标 1.2 m/s，地形参数低于当前复杂地形版本 |

视频来自记录的物理轨迹，不是游戏录像或机身位置驱动动画。素材版本、解码帧数、片段来源与文件哈希见 [素材说明](media/README.md)和 [manifest](media/manifest.json)。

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

双击 [play-tripod.cmd](play-tripod.cmd) 从平地开始演示。跑动 2 秒后移除左前腿，随后三足前进、左转，7 秒后交还控制。按移动键可提前接管。普通试玩时也可以在运动中按 Z、X、C、V 任一键。每次只移除一条腿，切换地图或按 R 恢复完整机体。三足状态的前进、加速和倒退目标分别为 0.85、1.2 和 -1.0 m/s。

断腿后切换至独立的九关节 CPU MuJoCo 模型，保留机身与剩余关节的位姿和速度。首次编译可能短暂停顿。控制器采用解析逆运动学和三足轮换支撑，机身额外力矩每轴限制在 ±3800 N·m，平移由足地接触产生。这里没有训练断腿策略。

平地从站立、行走、小跑各四种初相位采样，分别移除四条腿。每次前进 3 秒、停车 1 秒、左转 2 秒、倒退 2 秒。开启辅助后 48 组保持直立，关闭后 48 组机身朝上轴均曾指向下方。未测试复杂地形。复测命令如下。

~~~powershell
python -m scripts.measure_leaper_motion --speeds 3.5 1.5 0 --snapshot-dir logs/limb_states
python -m scripts.measure_tripod logs/limb_states
python -m scripts.measure_tripod logs/limb_states --no-assist
~~~

## 文档与验证

- [技术架构、训练方法与简历项目描述](LEAPER_TECHNICAL_REPORT.md)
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
