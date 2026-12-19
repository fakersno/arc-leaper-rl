# 单腿损伤后的地形移动

[启动菜单](play.cmd) 选择 3，默认跑动两秒后移除左前腿。普通试玩可以随时按 Z、X、C、V 移除左前、右前、左后、右后腿。W 走，Shift+W 跑，S 倒退，A/D 转向，R 恢复。演示时按移动键可立即接管。每次支持缺一条腿。

## 策略如何工作

完整机体沿用四足模型。断腿时重新编译缺失对应肢体与驱动器的九关节模型，映射原机身和剩余关节的位姿及速度。在前 0.18 秒平滑过渡到三足目标。接管时可能因编译短暂停顿。

三足模型在 CPU 上运行。每秒 30 次更新策略，每秒 120 次积分。策略使用 13 个输入，包含偏置、运动档位、速度误差、侧向速度、转向、地面坡度、粗糙程度、垂向速度和缺腿方位。9×13 权重矩阵经 tanh 和低通滤波输出步幅、侧移、转向、步频、抬腿、侧倾、俯仰、平衡刚度和高度修正。解析逆运动学将足端轨迹转为关节目标。地形采样来自仿真高度场，未接入视觉。

辅助力矩只作用在机身旋转自由度，每轴限制为 ±3800 N·m。控制器根据局部坡面和角速度调节姿态，没有对机身施加平移力或直接写入前进位置。

## 训练

1. 在种子 2026 的训练图集上用增强随机搜索（ARS）做无梯度强化学习。四种缺腿位置共享一套权重。随训练增加地形难度，随机化起点、初相位、前进速度和转向，并在每段中反转转向指令。奖励考虑速度、累计前进、方向、侧滑、接触点滑动、垂直速度、机身摆动、关节二阶差分和翻倒。
2. 最终一轮训练使用随机种子 482。120 次更新，每次 16 个正负扰动方向，每个方向使用相同的两组场景对比，取前 10 个方向更新。每 5 次用固定的 32 组验证场景选模。第 120 轮验证平均回报为 0.394，零权重起点为 0.168。[训练记录](data/leaper/policies/tripod/training.jsonl)
3. 针对机身触碰凸脊、落脚被卡住的情况，在训练图集的最高难度凸脊上用交叉熵搜索校准七项步态参数。8 轮，每轮 24 个候选和 12 个场景。根据局部地形突起程度渐进调整步频、支撑时长、抬脚、支撑宽度、机身高度、步幅和预瞄距离。[校准记录](data/leaper/policies/tripod/crests.jsonl)最后一行和 [ARS 权重](data/leaper/policies/tripod/ars.npy)一起用于试玩。

## 评测方法

三个地图种子为 317、911、1499，难度均为 1.0。317 和 911 参与开发对比，1499 在校准完成后测试。固定坡道、台阶等几何不会随种子变化，不能把三组当成完全独立的地图。每类地图分别从四足行走或跑动第 75 个控制帧取状态，移除一条腿后开始计分。评测不覆盖断腿前的四足表现。每个种子、地图、缺腿位置和指令仅用一个初始快照。

单项测试每次 6 秒，前 1.5 秒计翻倒，后 4.5 秒统计跟踪表现。翻倒判据为机身向上轴与世界向上轴点积小于 0.45。表中达标要求无翻倒、稳态平均机身前向速度误差不超过 0.35 m/s、平均偏航角速度误差不超过 0.15 rad/s。该标准用于比较速度与转向，不能单独证明动作自然或无侧滑。

| 动作 | 目标 | 平均实测 | 达标次数 |
|---|---:|---:|---:|
| 行走 | 1.05 m/s | 1.03 m/s | 102/108 |
| 跑动 | 2.10 m/s | 2.06 m/s | 101/108 |
| 行走左转 | +0.40 rad/s | +0.435 rad/s | 105/108 |
| 行走右转 | -0.40 rad/s | -0.392 rad/s | 102/108 |
| 原地转向 | +0.45 rad/s | +0.476 rad/s | 105/108 |

540 次单项测试无翻倒，515 次达标。平地、坡道、碎石各 60/60，楼梯、侧坡、坑洼各 57/60，方块 55/60，凸脊 51/60，混合地形 58/60。凸脊平均跑速 1.80 m/s，方块 1.83 m/s。部分场景仍有降速、滑动和侧漂。

| 同指令对照 | 平均前向速度误差 m/s | 平均角速度误差 rad/s | 触地滑动 m/s | 关节二阶差分 rad/帧² |
|---|---:|---:|---:|---:|
| 原固定三足控制 | 0.780 | 0.097 | 0.794 | 0.020 |
| 地形控制和凸脊校准，ARS 权重清零 | 0.110 | 0.031 | 0.605 | 0.030 |
| 完整三足策略 | 0.093 | 0.027 | 0.593 | 0.031 |

旧版同样接收新速度指令，超过旧试玩的 1.2 m/s 上限。大部分跟踪提升来自地形控制与步态校准。ARS 进一步改善了速度跟踪和滑动，但关节二阶差分未改善。机身横滚和俯仰合成角速率从旧版 0.397 增至 0.466 rad/s。关闭力矩后，种子 317 的 180 次测试中 179 次翻倒。无触地帧时滑动记为 null。

另测 108 组连续动作，每组依次走、跑、跑动左转、行走右转、原地转、停，每段 2 秒。无翻倒，停车末秒平均平面速度 0.096 m/s，两组方块地形超过 0.35 m/s。仿真测试直接输入运动目标，试玩另有键盘平滑。跑动采用更高步频和更短支撑时间，未以腾空比例作为验收指标。

[全部逐项与连续测试记录](data/leaper/policies/tripod/)

## GPU 无辅助力矩 RL（TripodRLEnv）

上面的 ARS 方案仍需机身辅助力矩（每轴 ±3800 N·m）；新增的 9 关节纯物理环境 `TripodRLEnv`（`src/instantmimic/envs/leaper/tripod_rl.py`）在每个控制步强制 `qfrc_applied = 0`，只用 9 个关节驱动器完成三足行走。模型由 `data/leaper/tripod_fl.xml`（`build_tripod_mjcf` 从完整四足模型移除左前腿生成），基础配置为 `config/leaper/tripod_rl.yaml`。

- 观测 40 维：机身姿态/角速度/线速度、9 关节角与角速度、上一动作、命令 `(vx, vy, yaw)`；动作 9 维直接驱动关节目标，带 22 ms 伺服滞后与 650 rad/s² 加速度上限；回合 12 s，命令每 75 步随机采样。
- 训练分三轮：v1（`tripod_rl`，1500 轮，36.86M 帧，约 2 分钟）→ v2（`tripod_rl_v2`，从 v1 续训 6000 轮，提高前向/偏航跟踪权重并加线性误差罚，但出现行走跌倒与原地转倾向）→ v3（`tripod_rl_v3`，从 v1 续训 5000 轮，前向/偏航权重 3.0/2.0 加乘积型联合跟踪奖励 1.8）。发布权重为 v3 最佳检查点 `data/leaper/policies/tripod_rl/checkpoints/agent_iter_5000.pt`。
- 评测协议：平地、4 并行环境、180 步/场景；前进速度取**机体前向**投影（旧版直接取世界 x 速度，转弯时因航向旋转会低估前进速度，已修正）；评测关闭随机命令，由脚本逐拍写入指令；`max|qfrc_applied|` 全程为 0。

| 动作 | 指令 (m/s, rad/s) | 跌倒 | max abs(qfrc_applied) | 实测前向 m/s | 实测偏航 rad/s |
|---|---:|---:|---:|---:|---:|
| 站立 | 0.0, 0.0 | 0 | 0.0000 | +0.003 | −0.010 |
| 行走 | 1.0, 0.0 | 0 | 0.0000 | +0.971 | −0.014 |
| 左转 | 0.9, 0.4 | 0 | 0.0000 | +0.891 | +0.371 |
| 倒退 | −0.65, 0.0 | 0 | 0.0000 | −0.601 | −0.003 |

四个场景全部无跌倒且外力矩恒为零。同样按修正后的机体前向口径，初版 v1 的左转前进为 0.872、偏航 0.307，行走 0.939，倒退 −0.577；v3 的左转前进 0.891、偏航 0.371（目标 0.4），行走 0.971，倒退 −0.601，各动作误差更小。RL 版本只在平地/默认地形模型上训练评测，尚未跑 ARS 的九类复杂地形图集，也未接入 `play.cmd` 的断腿演示。原有 ARS + 地形控制 + 凸脊校准权重保留为三足试玩与复杂地形评测的默认方案。

~~~powershell
python -m instantmimic.train --config-name leaper/tripod_rl_v3
python -m scripts.eval_tripod_rl
python -m pytest tests/test_leaper_tripod_rl.py -q
~~~

## 复现

在项目根目录运行，四足快照需要可用的 CUDA 环境。训练与三足评测使用 CPU。以下命令保留随仓库提交的权重，新的训练文件存放在 logs。默认评测读取已发布的权重和凸脊校准。

~~~powershell
python -m scripts.train_tripod --iterations 120 --seed 482 --out logs/tripod_ars
python -m scripts.tune_tripod_crests --weights logs/tripod_ars/best.npy --out logs/tripod_ars/crests.jsonl
foreach ($seed in 317,911,1499) {
    python -c "from pathlib import Path; from instantmimic.envs.leaper.extreme_terrain import KINDS,emit,make_course; root=Path('logs/maps$seed'); root.mkdir(exist_ok=True); [emit(make_course(k,$seed),root/f'live_{k}.xml') for k in KINDS]"
    python -m scripts.measure_leaper_motion --course-dir logs/maps$seed --all-snapshots --snapshot-dir logs/tri$seed
    python -m scripts.evaluate_tripod --course-dir logs/maps$seed --states logs/tri$seed --out logs/eval_$seed.jsonl
    python -m scripts.evaluate_tripod --course-dir logs/maps$seed --states logs/tri$seed --policies trained --sequence --out logs/sequence_$seed.jsonl
}
python -m scripts.evaluate_tripod --course-dir logs/maps317 --states logs/tri317 --policies trained --no-assist --out logs/no_assist_317.jsonl
python -m pytest tests/test_tripod.py tests/test_tripod_policy.py -q
~~~
