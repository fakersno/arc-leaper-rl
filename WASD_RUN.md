> 人形模型实验记录，需要另外提供人形权重。Leaper 试玩请使用 [play.cmd](play.cmd)。

# 无参考动作人形控制

此文件记录旧版无参考策略。根据后续“允许参考动作辅助，优先走得自然”的要求，默认启动入口已切换到新版，见 [NATURAL_RUN.md](NATURAL_RUN.md)。旧版模型和证据保留不变，可用 `play-wasd.ps1 -Checkpoint <本文件记载的旧模型路径> -OutputDirectory workspaces/wasd-baseline-replay` 单独回放。

目标：在物理模拟中训练可实时接收 W/S 前后速度、A/D 左右转向指令的人形，松键停止。

源码版本沿用 `d53762ce1854dd388a3c33bf18bc6d8bc56bc731`，不更新仓库。
新增任务：`instantmimic.envs.humanoid_wasd:Humanoid-WASD-v0`。
配置：`config/humanoid/wasd.yaml`。
身体：仓库自带 `data/humanoid/mjcf/humanoid_pd.xml`，28 个受力限幅的 PD 执行器。
训练完全不读取动作文件，不使用参考姿态序列、预训练行走策略或运动匹配奖励。
身体从固定静态站姿初始化，通过速度、转向、直立及控制平滑奖励学习。

## 本次预算与记录

- 1 轮成功启动检查（此前接线错误的检查未产生可用训练结果）。
- 1 次正式训练，最多 6000 轮、1200 秒纯训练时间，先到者停止；不进行自动调参搜索。
- 2048 个并行环境，每轮采样 24 步，策略 30Hz，物理 120Hz。
- 保留环境、动作、PPO 更新的 CUDA Graph 和编译。
- 原始控制定义：W=+0.8m/s，S=-0.4m/s，A=+0.6rad/s，D=-0.6rad/s；可组合前进和转弯。
- 正式运行：`logs/ppo/humanoid/wasd/2026-12-09_01-56-33_ppo_custom_wasd/`。
- 当前状态：已完成。第 2500 轮检查点通过全部 9 段指令切换测试（34 秒、1020 步），0 次跌倒；录制同一模型时再次通过。
- 选择的交付模型：`logs/ppo/humanoid/wasd/2026-12-09_01-56-33_ppo_custom_wasd/checkpoints/agent_iter_2500.pt`。
- 该检查点采样量：122,880,000 个控制步样本；随机种子 42。
- 在等待第 2500 轮独立验证期间训练继续，已另存第 3000 轮完整检查点。验证通过后主动停止训练，未耗尽 6000 轮/20 分钟纯训练上限；交付使用实际通过验证的第 2500 轮，不把后续未验证检查点冒充已验证模型。
- 实测最后两秒平均：前进 0.80m/s、后退 -0.40m/s、原地左转 +0.62rad/s、原地右转 -0.55rad/s；行进左右转弯和停止也全部通过。
- 证据：`workspaces/wasd/evaluation-2500.json`、录制时的 `evaluation.json`、完整时序 `evaluation.csv`、结构化交付记录 `result.json`。
- 视频：`workspaces/wasd/wasd-demo.mp4`，960×720、30fps、34 秒；已完整解码 1020 帧，并检查开头、中间、结尾及不同指令画面。

## 验证方法

`play_wasd.py --mode evaluate` 运行固定的 34 秒指令切换：站立、前进、停止、后退、左右原地转向、左右前进转弯、停止。统计整个过程的跌倒次数及各段最后两秒的速度。
每段验收为前后速度误差小于 0.3m/s、转向角速度误差小于 0.35rad/s、平均绝对横向速度小于 0.3m/s、无跌倒；停止和原地转向还要求平面移动速度小于 0.25m/s。整个过程全部通过才标记成功。
评估仅通过同一套指令张量控制策略，不直接修改身体速度、位置或朝向。

键盘映射、方向奖励、跌倒与超时区分、CUDA 图实时读取新指令共 4 项测试已在实际执行后通过。加上既有运行调度和评估测试，共 75 项通过；配置全量静态审计无失败，Ruff 和 diff 检查通过。
本机 Warp 的 CPU 内核编译出现错误，物理内核测试使用项目实际要求的 CUDA 后端；未声称 CPU 后端通过。

## 启动

在工程根目录运行 `./play-wasd.ps1`。
点击 `InstantMimic - WASD Humanoid` 窗口获取焦点后，按住 W/S 前进后退，A/D 左右原地转向；W+A / W+D 边走边转。松键停止，右上角 RESET 按钮恢复初始站姿，Esc 退出。
脚本仅在自身窗口有焦点时响应移动键，带约 0.12 秒按键防抖。物理惯性意味着松键后需要短暂减速。
已通过桌面工具检查实时画面，并实际发送 W/A/S/D，观察到对应策略指令进入和释放后回到 STOP；Esc 正常结束进程。测试日志为 `viewer-check2.log` 和 `viewer-final.log`。
右上角 RESET 按钮也已实际点击验证，恢复初始站姿，见 `workspaces/wasd/viewer-button.log`。

本机 MuJoCo 原生 passive viewer 出现白屏/输入回调异常，因此交互入口改为同一 MuJoCo 渲染器绘制的 OpenCV 窗口，物理和策略执行不变。窗口显示当前目标速度、实际速度、跌倒计数及按键提示。

`./play-wasd.ps1 -Mode evaluate` 进行有限指令测试。
`./play-wasd.ps1 -Mode demo` 录制同一指令切换演示。
`workspaces/wasd/checkpoint.txt` 已指向交付模型。请保留原始运行目录下的 `run_bundle/` 和本工程源码、模型资产；不要只移动 `.pt` 文件。

这是简单地面上的人形控制原型：没有训练跳跃、楼梯、碰撞恢复、复杂地形或推搡鲁棒性，也未将模型接入 Unreal；自然步态和更广泛的稳定性仍可继续改进。
