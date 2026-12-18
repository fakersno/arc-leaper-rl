# ARC Leaper RL

**参考 ARC Raiders 跳跃者（Leaper）的个人机器学习与物理角色控制项目。**

我在这个项目中探索如何将程序化角色建模、地形感知运动控制和强化学习结合，让四足机械角色在物理仿真中前进、冲刺、转向和停止。项目基于 **InstantMimic、MuJoCo Warp 与 PyTorch** 二次开发。

维护者：[fakersno](https://github.com/fakersno) · [快速运行](#快速运行) · [技术文档](LEAPER_STEERING.md) · [大跳实测数据](media/leaper-p0.csv)

## 最新演示 · 追击模式

模式 7 的两段实测均为原速回放。点击画面观看视频。

| 地形 5 · 碎石地走跑跳 | 地形 6 · 方块地步行 |
| --- | --- |
| [![碎石地扑击](media/images/pursuit-rubble.jpg)](media/pursuit-rubble.mp4) | [![方块地步行](media/images/pursuit-blocks.jpg)](media/pursuit-blocks.mp4) |
| `play.cmd pursuit --kind rubble` | `play.cmd pursuit --kind blocks` |

[观看原速对比视频（左侧 ARC Beast，右侧 Pursuit）](media/leaper-pursuit.mp4)

运行 `play.cmd pursuit`，或双击 [play.cmd](play.cmd) 选择 **7**。按 W 快走，Shift + W 冲刺，A / D 原地旋转或跑动急转，空格扑击。

在同一平地场景下，从四个步态相位分别启动，测得以下平均值。

| 动作 | ARC Beast | Pursuit |
| --- | ---: | ---: |
| 快走 | 1.43 m/s | 2.14 m/s |
| 冲刺 | 3.43 m/s | 5.45 m/s |
| 冲刺左转 | 15.8°/s | 26.2°/s |
| 原地左转 | 32.4°/s | 57.6°/s |

追击模式冲刺 32 个控制帧后起跳，四次离地至触地的前向位移为 31.4～32.4 m，机身相对离地点升高 7.5～8.5 m。

地面运动从 ARC Beast 转向权重继续训练 240 轮。扑击由关节控制器结合足底载荷触发蹬地。训练命令为 `python -m instantmimic.train --config-name leaper/pursuit seed=42`。

## 四足蹬地大跳

[![Leaper 静止起跳、空中舒展与落地缓冲的原速回放](media/images/leaper-p0.gif)](media/leaper-p0.mp4)

[观看完整视频，含慢放与三组起跳测试](media/leaper-p0.mp4) · [下载 MP4](https://raw.githubusercontent.com/fakersno/arc-leaper-rl/main/media/leaper-p0.mp4) · [120 Hz 采样数据](media/leaper-p0.csv)

运行 `play.cmd arc_beast`，或双击 [play.cmd](play.cmd) 选择 **5**，按 **空格** 起跳。按 **Tab** 切换角度，按 **R** 重置。

起跳时，四腿先屈曲蓄力，再短时将关节扭矩上限提高到常态的 7 倍，靠蹬地获得冲量。腾空后降低电机刚度，腿部随惯性、关节角度和机身转动舒展。落地时分别读取四足受力，配合机身阻尼恢复平衡。

| 平地起跳指令 | 空中前移 | 相对离地点上升 | 触地 0.53 秒后水平速度 |
| --- | ---: | ---: | ---: |
| 静止 | 29.67 m | 9.34 m | 0.06 m/s |
| 步行（1.5 m/s） | 26.01 m | 7.79 m | 0.44 m/s |
| 跑动（3.5 m/s） | 21.63 m | 7.26 m | 0.92 m/s |

数据来自 ARC Beast 平地仿真，每种指令各一次。前移距离从离地算到首次触地，不含落地滑行。步行和跑动指令在缓冲末段逐渐恢复。不同步态相位与地形会影响结果。

## 三足混合地形演示

完整机体使用 Contact 与 Steering 策略，行走目标 1.5 m/s，跑动 3.5 m/s，混合地形跑动 3.0 m/s。任意单腿损伤后，专用三足策略结合地形适配和限幅辅助力矩继续运动。

[![最新三足混合地形演示](media/images/tripod-latest.jpg)](media/videos/tripod-latest.mp4)

[观看三足演示](media/videos/tripod-latest.mp4) · [启动菜单](play.cmd)

视频来自当前物理试玩程序，展示起步、右后腿损伤、三足前进与转向。

| 测试 | 最新结果 |
| --- | --- |
| 三足行走 / 跑动实测 | 1.03 / 2.06 m/s |
| 九类地形、三个种子、四种断腿位置 | 540 次测试，515 次达到速度和转向误差目标，零翻倒 |
| 连续走跑和转向 | 108 组，零翻倒，2 组停车滑动偏大 |
| 自动化回归 | 38 项通过 |

凸脊和方块仍有降速与脚滑。部分固定地形在不同种子下重复，测试不能推断为任意地形稳定通过。

[断腿训练与逐项数据](LEAPER_TRIPOD_RL.md) · [转向训练](LEAPER_STEERING.md) · [走跑训练](LEAPER_CONTACT.md)

## 项目内容

![程序化重建的 Leaper 模型](media/images/leaper-model.png)

- **角色建模**：程序化重建四条 yaw / pitch / knee 腿链，共 12 个受控关节；视觉网格与简化碰撞分离，并验证站立和动力学一致性。
- **混合运动控制**：足端参考与地形适配 IK 提供基础动作，PPO 学习关节目标残差，PD 执行器与接触求解产生机身运动。
- **地形感知**：144 维策略输入包含 9×9 局部高度扫描，结合坡面参考坐标系、水平速度反馈与静止控制规则。
- **并行训练与验证**：扩展 1024 环境的训练任务、独立穿越评估、轨迹记录、模型选择和 TorchScript 导出验证。
- **实时演示**：物理 120 Hz、策略 30 Hz、显示目标 60 Hz；独立时钟、显示插值、分块地形 LOD、场景预热与运行时地形切换。

底层 PPO、GPU rollout、CUDA Graph 和通用训练框架来自 InstantMimic；本项目不将这些上游能力描述为从零原创。个人项目扩展与来源记录见 [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md)。

## 机械兽实验模式

双击 play.cmd 选 4，或运行 `play.cmd beast`。直行、转向分别使用独立 PPO 网络，按转向输入逐步混合关节动作。两者共用 120 Hz 二阶伺服目标跟踪器（25 ms 时间常数、速度和加速度限幅）及随速度改变支撑期与抬腿高度的对角步态。惯性来自执行器目标响应，机体质量保持不变。

从本地机械步态 V3 第 800 轮继续微调，再从直行第 40 轮分支训练转向。两次训练各 1024 环境 × 24 步 × 40 轮。可用 `python -m instantmimic.train --config-name leaper/beast` 从发布权重继续训练，转向配置为 `leaper/beast_turn`。

[平地实测记录](data/leaper/policies/mechanical/)中，两个起步相位的平均走跑速度为 1.57 和 3.54 m/s。相对 V3，行走接触点速度从 0.23 降至 0.17 m/s，机身高度标准差从 3.9 增至 5.0 cm，跑动接触点速度从 0.30 增至 0.35 m/s。单相位原地、走、跑、倒退连续转向均未翻倒。复杂地形未验收，默认仍为 Contact 与 Steering。

## 默认走跑模型

双击 [play.cmd](play.cmd) 后按回车 从平地开始。W 和 Shift+W 分别使用 1.5 和 3.5 m/s。混合地形跑速目标为 3.0 m/s。直行使用 Contact 第 80 轮权重，按 A/D 后渐进混入 Steering 第 240 轮权重。松开后平滑退出转向，再保持当前朝向。[转向实测](LEAPER_STEERING.md)和[上一版走跑对照](LEAPER_CONTACT.md)。

## 地形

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
./play.cmd arc_beast
```

双击 `play.cmd` 会自动按锁文件同步依赖。按 1 或回车自由走跑，2 进入混合地形，3 观看断腿演示，4 体验旧版机械兽，5 进入 ARC 机械兽，6 选择其他模型，0 退出。也可用 `play.cmd terrain --seed 317 --difficulty 1.0` 直接进入混合地形。

| 按键 | 操作 |
| --- | --- |
| W / S | 前进 / 倒退，目标 1.5 m/s |
| Shift + W | 向前小跑，混合地形目标 3.0 m/s，其他地形 3.5 m/s |
| A / D | 转向 |
| 空格 | 向前大跳，冷却结束后可再次起跳 |
| Z / X / C / V | 移除左前、右前、左后或右后腿，R 重置恢复 |
| 1～9 | 切换地形并回到对应起点 |
| 鼠标左键拖动 / 滚轮 | 环绕机体旋转 / 缩放 |
| 鼠标右键拖动 | 平移并脱离跟随，自由观察场景 |
| Tab | 循环切换跟随、后方、侧面、正面、俯视 |
| F / H | 恢复所选视角跟随 / 重置相机与缩放 |
| R / Esc | 重置 / 退出 |

当前权重、冻结配置与验收数据位于 [策略目录](data/leaper/policies/)。

## 三足移动

双击 [play.cmd](play.cmd) 选择 3 从混合地形开始演示。跑动 2 秒后移除左前腿，随后三足前进、左转，7 秒后交还控制。按移动键可提前接管。普通试玩时也可以在运动中按 Z、X、C、V 任一键。每次只移除一条腿，切换地图或按 R 恢复完整机体。三足状态的行走、跑动和倒退目标分别为 1.05、2.10 和 -0.90 m/s。可运行 `play.cmd tripod --kind ridges --tripod-demo rr` 体验连续凸脊上的右后腿损伤。

断腿后切换至九关节 CPU MuJoCo 模型，保留机身与剩余关节的位姿和速度。首次编译可能短暂停顿。专用策略根据缺腿位置、速度误差和地形调整步态，辅助力矩每轴限制在 ±3800 N·m，平移由足地接触产生。

[训练报告及复测命令](LEAPER_TRIPOD_RL.md)记录了九类地形、三个种子、四种缺腿位置的结果。540 次单项测试有 515 次达到速度与转向误差目标，108 次连续测试均未翻倒。凸脊与方块仍可能造成滑移和降速。旧版固定三足控制器保留用于对照。

## 文档与验证

- [演示素材](media/README.md)
- [保留的上游 README](UPSTREAM_README.md)

```powershell
uv run --no-sync pytest tests/test_leaper_model.py tests/test_leaper_terrain.py tests/test_leaper_live.py -q
uv run --no-sync python scripts/validate_project_release.py
```

主要代码位于 `src/instantmimic/envs/leaper/`、`config/leaper/`、`play_leaper_live.py` 和 `src/instantmimic/rendering/leaper_lod.py`。内部保留 `instantmimic` 包名以兼容上游训练栈。

## 致谢与许可

本仓库是个人项目的独立仓库，基于 [InstantMimic](https://github.com/Scripter36/InstantMimic) 二次开发，保留其 Apache-2.0 许可、版权和第三方声明。详见 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。附带的其他上游模型 / 数据适用其各自来源声明。

ARC Raiders / Leaper 仅作为外观灵感来源。本项目非官方、无关联或背书；展示网格由程序生成，不分发从游戏提取的官方模型、纹理或游戏截图。
