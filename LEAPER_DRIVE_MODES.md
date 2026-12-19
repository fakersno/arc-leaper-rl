# 纯模型驱动 vs IK 残差：一页看懂

> 一句话：**IK 残差**是“手写步态先算好关节角，网络只做小幅修正”；**纯模型驱动（直驱）**是“网络自己输出整条腿的关节目标角，IK 不再参与控制”。
> 类比：前者像**辅助驾驶**（车道线由系统画，司机只微调方向），后者像**线控直驾**（方向盘转角完全由模型给出），两者都还要经过同一套底盘执行器（伺服 + MuJoCo 物理）。

## 控制公式（唯一关键区别）

```text
IK 残差（contact / steering / feral / pursuit / mechanical ...）
  IK 目标 = arc_style_gait(phase, cmd) + foot_reference(地形)
  ctrl    = IK 目标 + action_scale(≈0.25) × 策略输出          ← IK 始终在回路里

纯模型直驱（joint_native_dr_v3，play 选项 9）
  退火期  ctrl = (1-ramp)·IK目标 + ramp·中立站姿 + scale·策略输出
  发布时  ramp=1（direct_anneal_start:-1, steps:1）
          ctrl = 中立站姿(neutral_pose) + 0.80 × 策略输出     ← IK 不进控制
```

两者输出都再经过二阶伺服（滞后/限速/限加速度）→ MuJoCo 接触求解 → 观测回到策略；**物理、执行器、30 Hz 策略/120 Hz 物理节奏完全相同，差别只在 `ctrl` 是怎么算出来的。**

## 对照表

| 维度 | IK 残差 | 纯模型驱动（直驱） |
|---|---|---|
| 关节目标来源 | IK 公式为主，网络只修残差 | 网络输出 12（或 9）个关节目标为主 |
| 策略输出幅度 | 小修正，`action_scale≈0.25` | 主驱动量，`scale=0.80` + 固定中立偏置 |
| 步态/相位 | 相位与步态参数直接生成动作 | 相位不在控制里；默认仍作为观测 `49:50` 和训练先验 |
| 网络犯错的空间 | 被 IK 兜底，容错高但上限受限 | 直接反映在关节目标上，更灵活也更依赖训练 |
| 训练依赖 | 残差 PPO，起步快、稳定 | 先退火再直驱；仍带 `teacher 0.20` / `extension 0.45` 奖励先验 |
| 步态/风格 | 步态由手调参数决定 | 相位不在控制里；默认仍作为观测 `49:50` 和训练先验；可接 AMP 学风格（当前默认关闭） |
| 当前代表权重 | `contact`/`steering`（选项 1）、`feral_endurance`（选项 8）、`pursuit`（选项 7） | `data/leaper/policies/joint_native_dr_v3/checkpoints/best_agent.pt`（选项 9）、`tripod_rl`（三足） |
| 平地 6 段诊断（0 跌倒） | 旧残差默认未纳入该套件 | v3：walk 1.511 / trot 3.467 / turn 前向 1.486 + 偏航 0.371 / reverse −1.094，滑动 0.146–0.239 |
| 三 seed 地形均分 / 通过 | `joint_native` 旧基线约 0.926 / 0.951（参考） | DR v3 0.919 / 0.938 |
| 试玩入口 | 双击后直接回车进选项 1 | 选 **9** 或 `play.cmd joint_native` |

## 现在哪些是“纯”，哪些还不是

- **是纯策略驱动**：默认直驱 `joint_native_dr_v3` 的跑、走、转向、倒退——`ctrl` 里的关节目标完全来自网络；三足 RL（选项 9 之外的 `tripod_rl` 权重）连观测里都没有相位，控制通路最干净，且机身外力矩恒为 0。
- **还不是“无先验端到端”**：直驱的四足训练仍保留 IK 老师奖励（`direct_teacher_weight: 0.20`）、膝关节延展奖励（0.45）、相位观测 `sin/cos` 等人工先验；AMP 风格判别器目前实验未启用。
- **脚本仍在**：空格大跳是 `LeapSkill` 按足底载荷触发 + 助推（非策略）；室内导航有 A*；指令生成/平滑、视角与试玩包装是规则；`play.cmd` 默认回车项也仍是 IK 残差模型。

## 怎么快速判断当前是不是直驱

1. 看配置：`direct_control: true` 且 `direct_anneal_start < 0` → 发布后即直驱；否则是 IK 残差。
2. 看动作公式：`_apply_action` 走 `apply_annealed_kernel`（直驱分支）还是 `apply_kernel`（`IK + action_scale×action`）。
3. 看菜单：选项 **1/7/8/4/5** 是 IK 残差；**9** 是纯直驱；**6** 里选到 `joint_native_dr_v3`/`tripod_rl` 才直驱；**3** 是旧 ARS + 规则控制 + 辅助力矩（既非残差也非纯 ML）。

## 下一步让“纯”更彻底

要把默认菜单也切到直驱、并把跳跃交给策略，剩下三件事：① 菜单 1 指向 `joint_native_dr_v3`；② 用 `no_phase_obs: true` + `direct_teacher_weight: 0` 做去先验消融，验证是否掉地形通过率；③ 把空格大跳从 `LeapSkill` 替换为训练出的跳跃策略（或接 `--joint-only-leap` 的纯关节版本）。
