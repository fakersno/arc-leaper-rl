# 转向与连续步态

在 Contact 第 80 轮基础上继续训练 240 轮，共 5,898,240 个仿真步。训练提高了转弯和原地踏步的采样频率，每 2.5 至 4 秒重新采样指令。步态参考的转向倍率从 6 降到 3，角速度指令每个物理控制周期最多变化 0.052 rad/s。

单独用新权重直行时小跑滑动增加。默认播放器在同一个物理实例中混合两套策略输出，进弯约 0.33 秒，出弯约 0.47 秒。左右连续变向时保持转向策略，松开后延迟 0.4 秒再锁定新朝向。镜头沿最短角度跟随，时间常数为 0.18 秒，不改动物理姿态。保留 data/leaper/policies/contact 和 steering 两个目录以使用完整组合。指定其他路径的权重会单独运行。

## 平地复测

相位 0、0.5，分别测试站立、前进、跑动、倒退。每次先保持 1.5 秒，左转 3 秒，立即换右转 3 秒，最后松开转向 1.5 秒。两版各 32 段，无跌倒或提前截断。每个转弯段按 30 Hz 记录瞬时偏航速度绝对值的最大值，再跨方向和相位取平均。滑动指标为触地帧的接触点平均水平速率。比较包含速度指令、控制器和模型变化。

| 动作 | 旧峰值 rad/s | 新峰值 rad/s | 旧滑动 m/s | 新滑动 m/s |
|---|---:|---:|---:|---:|
| 原地转 | 2.247 | 1.101 | 0.936 | 0.492 |
| 行走转 | 1.194 | 0.829 | 0.442 | 0.229 |
| 跑动转 | 0.901 | 0.585 | 0.513 | 0.445 |
| 倒退转 | 1.346 | 0.941 | 1.018 | 0.289 |

原地转身更慢，末秒平均转速从 0.881 降到 0.585 rad/s。跑动转弯半径更大。松键段的平均横滚和俯仰合成角速率从 0.447 增至 0.467 rad/s。平地连续走、跑、走、停、退、停共 12 段，平均走速 1.47 m/s，跑速 3.45 m/s，倒退 1.44 m/s。未覆盖复杂地形和三足模式。指标不等同于主观观感。

[原版记录](data/leaper/policies/steering/turn_base.jsonl) · [新版记录](data/leaper/policies/steering/turn_final.jsonl) · [连续走跑](data/leaper/policies/steering/straight_final.jsonl)

~~~powershell
python -m instantmimic.train --config-name leaper/steering
python -m scripts.measure_leaper_motion --turn-test --legacy-turn --checkpoint data/leaper/policies/contact/checkpoints/agent_iter_80.pt --phases 0 0.5 --jsonl logs/turn_base.jsonl
python -m scripts.measure_leaper_motion --turn-test --phases 0 0.5 --jsonl logs/turn_final.jsonl
python -m scripts.measure_leaper_motion --continuous --speeds 1.5 3.5 1.5 0 -1.5 0 --phases 0 0.5 --jsonl logs/straight_final.jsonl
~~~
