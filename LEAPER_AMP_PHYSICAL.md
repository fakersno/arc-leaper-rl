# Leaper 物理参考 AMP 微调实验

2026-12-20，在 joint_native_dr_v3 上微调。保留 v3 默认权重和菜单 9。新权重供对照试玩。本轮没有修改跳跃控制。

## 结果

每个地形种子 288 条路线，114619、911、1499 各重复 3 次。每次 6 秒，沿用 score_feral 的存活、姿态、前进距离和横向偏移门槛。以下为本轮同机对照。通过率波动是 9 次评估的总体标准差。重复路线不等同于独立随机样本。

| 指标 | v3 | AMP 第 600 轮 | v3 与第 600 轮等权融合 |
|---|---:|---:|---:|
| 地形通过次数 / 2592 | 2447 | 2430 | 2456 |
| 地形通过率 | 94.41% ± 0.86 | 93.75% ± 0.63 | 94.75% ± 0.84 |
| 地形评分 | 0.9253 | 0.9156 | 0.9275 |
| 多相位移动滑脚 m/s | 0.2166 | 0.2378 | 0.2054 |
| 多相位机身横滚俯仰合成角速度 rad/s | 0.3171 | 0.3193 | 0.3117 |
| 多相位关节平均绝对加速度 rad/s² | 25.45 | 27.53 | 26.26 |
| 多相位前向平均速度绝对误差 m/s | 0.0688 | 0.0625 | 0.0655 |
| 试玩速度移动滑脚 m/s | 0.2210 | 0.2161 | 0.2221 |
| 试玩速度直线冲刺滑脚 m/s | 0.261 | 0.287 | 0.292 |
| 试玩组倒退滑脚 m/s | 0.202 | 0.149 | 0.197 |
| 试玩组站立高度标准差 cm | 4.37 | 2.58 | 3.50 |

多相位测试每个动作 16 个初始相位，转向涵盖左右两侧，预热 1 秒后统计 3 秒，关闭推力、随机扑跳、摩擦/质量/动作增益随机化和观测噪声。移动均值按动作等权，不计站立。分组选用 −1.2、1.6、3.6、5.0 m/s，走跑各带一个转向项目。用这组指标比较了中间检查点和融合候选。另用 −1、2.2、5.4 m/s 及走跑转弯复核。上述两套平地测试三版均无失败。试玩组只模拟指令速度，不含实时键盘包装。

结论：倒退和站立有收益，冲刺滑脚与关节加速度仍需改进。融合版在初筛中滑脚较少，复核时优势消失。地形差距小于重复波动。暂无充分依据替换 v3。未做同预算关闭 AMP 的继续训练，不能分离 AMP、继续 PPO 和学习率改变各自的贡献。

## 参考与训练

- 从 v3、初代 joint_native、feral_endurance 各采集 448 段物理仿真。每组筛选 32 段完整 2 秒片段，按滑脚、跟踪误差、姿态角速度、垂向速度变化评分。七组共 224 段，13,216 对相邻帧。目标为现有步态的稳定性，缺少独立的动画师风格样本。
- 每帧 37 维。27 维关节和角速度特征外，新增机身垂向速度、四脚与机身的高度差、四脚离地标记和指令组别。判别器根据策略样本的组别抽参考。离地标记来自地形高度阈值。重置边界、指令跨组、扑跳计时期间及原地旋转不加风格奖励。
- 策略输入仍为 400 维，保留相位、教师奖励和域随机化。AMP 权重 0.55，600 轮 × 1024 环境 × 24 步，共 14,745,600 步。训练回报最高点在第 60 轮，本文比较固定预算终点。推理无需判别器或样本库。

## 本地复现

在项目根目录和项目虚拟环境内执行。生成参考库需要项目已有的三个策略包和 live_flat 场景。仿真和训练存在运行间波动。

~~~powershell
python -m scripts.build_leaper_amp
python -m instantmimic.train --config-name leaper/joint_native_amp_physical
$v3 = "data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt"
$run = Get-ChildItem logs/ppo/leaper/joint_native_amp_physical -Directory | Sort-Object Name -Descending | Select-Object -First 1
$amp = Join-Path $run.FullName "checkpoints/agent_iter_600.pt"
$mix = Join-Path $run.FullName "checkpoints/blend_agent_iter_600.pt"
python -m scripts.average_policy_checkpoints $v3 $amp --alpha 0.5 --out $mix
python -m scripts.eval_leaper_style $v3 $amp $mix --out logs/style.json
python -m scripts.eval_leaper_style $v3 $amp $mix --live --out logs/live.json
python -m scripts.eval_leaper_suite $v3 $amp $mix --json logs/flat.json
foreach ($seed in 114619,911,1499) {
    1..3 | ForEach-Object { python -m scripts.score_feral $v3 $amp $mix --seed $seed }
}
python play_leaper_live.py --kind flat --checkpoint $mix
~~~

本机对照视频、原始记录和试玩脚本保存在 workspaces/amp-physical，训练权重保存在 logs/ppo/leaper/joint_native_amp_physical。两处均为本地忽略目录。

## 跳跃决策

沿用力驱动技能，优先验证起跳时机和落点。另以 v3 按现有 audit_joint_leap 的辅助模式测试，按试玩配置启用 pursuit 和 predator，2.2、5.4 m/s 分别预热 20、30、40 帧。6 次中 5 次通过落地后 1.5 秒稳定性检查。5.4 m/s 时三个前向位移分别为 −0.951、16.970、28.971 m。此测试没有指定目标点，不能用它推算命中率。先以目标位移和速度差计算起跳所需冲量，检查足底承重和路径空间，再按接触反馈减震和交还步态控制。如果不同坡度和受损条件下仍频繁落地失衡，优先试训短时落地恢复策略。
