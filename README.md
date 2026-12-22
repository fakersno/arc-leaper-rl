# ARC Leaper RL

**参考 ARC Raiders 跳跃者（Leaper）的个人机器学习与物理角色控制项目。**

我在这个项目中探索如何将程序化角色建模、地形感知运动控制和强化学习结合，让四足机械角色在物理仿真中前进、冲刺、转向和停止。项目基于 **InstantMimic、MuJoCo Warp 与 PyTorch** 二次开发。

维护者：[fakersno](https://github.com/fakersno) · [快速运行](#快速运行) · [技术文档](LEAPER_STEERING.md) · [大跳实测数据](media/leaper-p0.csv)

## 最新演示 · 10 号突袭 AMP

双击 `play.cmd` 选 **10**，或运行 `./play.cmd charge`。按 **W** 前进，配合 **Shift** 冲刺、**A / D** 急转，数字 **1–9** 切换地形。建议先在平地观察右前腿落地，再按 **5** 进入碎石地，按 **8** 进入坑洼地。

![同视角平地回放，左侧 9 号 DR v3，右侧 10 号突袭 AMP，依次站立、行走、冲刺、右转、急停](media/images/leaper-9-vs-10.gif)

[观看 30 FPS 原视频](media/leaper-9-vs-10.mp4) · [下载逐地形对比数据](media/leaper-9-vs-10.csv) · [训练配置](config/leaper/amp_posture.yaml)

10 号在平地直线冲刺实测达到 **5.40 m/s**。平地 448 组运动短测中，四条腿都至少承重一次。9 号有 447 组出现至少一条腿整段未承重。视频左侧使用原始 DR v3 权重，未启用镜像推理。

### 九种地形实测

每列共 4,608 组测试，覆盖 9 张地图、8 种指令和 64 个起步相位。每组预热 1 秒，再记录 3 秒。表中统计发生过摔倒的组数，越低越好。

| 地形 | 9 号 | 10 号不限速 | 10 号默认 |
|---|---:|---:|---:|
| 平地 | 0 | 0 | 0 |
| 横坡 | 4 | 1 | 1 |
| 碎石 | 0 | 0 | 0 |
| 坑洼 | 1 | 0 | 0 |
| 方块 | 52 | 38 | 26 |
| 山脊 | 53 | 33 | 13 |
| 台阶 | 29 | 20 | 20 |
| 斜坡 | 13 | 6 | 6 |
| 混合 | 15 | 18 | 18 |
| **合计** | **167** | **116** | **84** |

与 9 号相比，10 号不限速时摔倒组数减少 **30.5%**，默认设置下减少 **49.7%**。默认在山脊将冲刺指令限制到 3.2 m/s，在方块地形将冲刺转弯限制到 3.45 m/s。用 `./play.cmd charge --full-speed` 可解除这两项限制。

混合地形仍是弱项，10 号比 9 号多摔 3 组。方块地高速转弯也仍有滑脚。以上结果仅覆盖固定起点的短测，不包含跳跃或长距离连续穿越。

### 运动控制

10 号先用步态参考训练姿态网络，再进行 780 轮 PPO + AMP 训练，约 1,917 万环境步。运行时，姿态网络结合步态相位、运动指令和地形扫描预测关节目标，策略网络再做修正。两者共同驱动 12 个关节。空格大跳单独使用物理技能。

本表对比的是两个菜单模式。9 号在平地和混合地图用 DR v3，其余七张室外地图用 Rough。10 号按地形加载 `amp_charge`、`amp_field` 或 `amp_steps`，各自包含运行所需的姿态网络和参数。

<details>
<summary>模式 7 · 追击演示</summary>

![模式 7 · 地形 5 碎石地走跑跳](media/images/pursuit-rubble.gif)

![模式 7 · 地形 6 方块地步行](media/images/pursuit-blocks.gif)

</details>

## 项目内容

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

九类地形包括平地、坡道、台阶、侧坡、碎石形起伏、障碍块、沟脊、凹坑和混合地形。地图为 256×128 m，碰撞与感知使用 0.25 m 网格，支持固定种子重建及难度配置。

最高档生成参数包括 30° 纵坡、25° 局部侧坡、40 cm 台阶和 60 cm 障碍 / 凹坑。它们是生成范围，不代表已经通过对应运动能力验收。高度场为固定单层表面，不表示洞穴或重叠道路；块体不会独立滚动。远景使用 1 m 显示网格，物理和策略观测仍保持 0.25 m 分辨率。

## 模式 8 · 猛兽步态

运行 `play.cmd feral` 在平地走跑，空格大跳。`play.cmd feral --auto` 使用室内策略穿越隧道和厂房。P 显示点云，N 切换室内导航，WASD 随时接管。模式 7 保留原策略。室外默认权重为耐力复训第 74104 轮（`data/leaper/policies/feral_endurance/`），在种子 114619 / 911 / 1499 的 30 秒验证图集上通过率为 0.934 / 0.941 / 0.948，原 feral_field 第 150 轮为 0.778 / 0.774 / 0.753。

膝关节伸展侧限位从 −1.0 调到 −1.6 弧度。摆腿中段收膝，换步时增加前后伸展。平地试玩的步幅系数为 1.65，室内为 0.82，复杂地形为 0.65。室内外分别从 Navigator 和 Cloud 的权重继续训练。复训配置为 `leaper/feral` 和 `leaper/feral_field`，种子均为 42；室外默认权重来自 5 小时耐力复训 `leaper/feral_endurance`（种子 91857，从 Rough 第 480 轮继续，最终第 74104 轮，见 `data/leaper/policies/feral_endurance/`）。

### 复杂地形专项训练

模式 8 切到地形 2～8 时自动加载 Rough 权重。地形 9 的混合坡面沿用原室外权重，地形 2～9 共用新起跳控制。以 `play.cmd feral --kind stairs` 启动台阶地图。按空格后先检测足底载荷，至少两脚承重且机身姿态合适时蹬地，并在 4 个控制步内施加速度反馈助推。等待 16 步仍未获得支撑则取消本次起跳。

运行 `python scripts/build_leaper_rough.py` 生成 70%、90%、100% 难度的训练地图，再用 `python -m instantmimic.train --config-name leaper/rough seed=42` 从室外猛兽权重继续训练 480 轮。耐力复训使用 `python -m instantmimic.train --config-name leaper/feral_endurance seed=91857`，在 `endurance_atlas.xml` 上以 5 小时时间预算继续训练；本次运行共 74,104 轮迭代、1.82B 环境步，最终轮被选为室外默认权重。

### 纯策略直驱（joint_native）

[纯模型驱动 vs IK 残差一页对照](LEAPER_DRIVE_MODES.md) · [去参考退火实验](LEAPER_JOINT_NATIVE.md)把 IK 步态参考从控制回路移到训练奖励里：退火期 `ctrl = (1−ramp)·IK参考 + ramp·中立站姿 + 缩放·动作`，6000 轮后 ramp=1，策略直接输出 12 个关节目标角。最终权重 `data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt` 在验证图集（3 种子 × 3 次重复）上平均通过率 0.951、评分 0.926，与 IK 残差基线（通过率 0.945、评分 0.925）统计持平（单次评测波动约 ±0.01）；平地连续走跑停 12 段与转向 32 段 0 跌倒，行走接触滑动 0.144 m/s（单次测量，残差基线 0.281）。`play.cmd models` 或菜单 6 可选中该模型试玩；尚未替换默认入口。

## 模式 7 · 点云感知

运行 `play.cmd pursuit --kind blocks` 或 `play.cmd pursuit --kind rubble`。按 P 切换点云显示，感知始终开启。加 `--no-cloud` 可使用原版模式 7。

每个控制步从机身发射 32 条射线，探测 8 米内的静态地形。缓存最近 16 步的世界坐标命中点，按扫描时刻和俯角选取 64 个样本，转换到以机身为原点的航向坐标系。青色点显示完整缓存。PointNet 使用共享 MLP 和最大值、均值池化，将空间特征融合到原有 144 维观测。室内地图额外使用水平和上仰射线，取地面与静态轴对齐盒体的最近交点。配置 `cloud_3d: true` 或场景含旋转盒体时切换到 3D 射线路径，支持任意朝向盒体（OBB）与动态球体障碍；运行时调用 `env.unwrapped.set_cloud_spheres(tensor[M,4])`（`cx, cy, cz, r`，`None` 清空）即可更新移动障碍，容量由 `cloud_sphere_capacity` 配置（默认 16）。

运行 `play.cmd pursuit --auto` 依次穿过隧道、绕开厂房货垛、出门扑跳并在目标附近停下。默认目标为 (84, 0)，可追加 `--goal 70 5` 指定世界坐标。手动模式按 0 进入室内地图，N 开关导航，WASD 接管，空格请求跳跃。

室内地图采用 A* 规划静态路线，点云辅助转向，PPO 控制步态。跳跃前沿朝向检查 40 米范围内的静态碰撞盒、地图边界和近处点云。这个保守判定针对当前平底地图，低顶和狭窄处会拒绝起跳。导航不预测移动障碍。

运行 `python scripts/build_leaper_indoor.py` 重建导航地图，运行 `python -m instantmimic.train --config-name leaper/navigator seed=42` 从室内策略继续训练。

复训命令为 `python -m instantmimic.train --config-name leaper/cloud seed=42`。从 Pursuit 第 240 轮权重继续训练 60 轮，部署第 40 轮权重。

## 快速运行

交互演示已在 **Windows + NVIDIA CUDA GPU** 上验证，Python 要求为 3.12。需要 uv、兼容的 NVIDIA 驱动和可用的 OpenGL 显示环境。

```powershell
git clone https://github.com/fakersno/arc-leaper-rl.git
cd arc-leaper-rl
uv python install 3.12
uv sync --locked --python 3.12
./play.cmd charge
```

双击 `play.cmd` 会自动按锁文件同步依赖。按 1 或回车自由走跑，2 进入混合地形，3 观看断腿演示，4 体验旧版机械兽，5 进入 ARC 机械兽，6 选择其他模型，7 进入追击模式，8 体验猛兽步态，9 体验 DR v3，10 体验突袭 AMP，0 退出。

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
