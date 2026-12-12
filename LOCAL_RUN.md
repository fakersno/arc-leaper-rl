# 本机人形行走训练

- 目标：训练随附的物理人形行走策略，保存检查点、有限时长评估和视频。
- 源码：https://github.com/Scripter36/InstantMimic.git
- 版本：d53762ce1854dd388a3c33bf18bc6d8bc56bc731（v0.3.0）
- 工程路径：`InstantMimic/`（相对于 E:/GPTProject）。
- 配置：`humanoid/imitation/walk_pd`；身体和演示动作均随仓库提供。
- 预算：1 轮启动检查，1 次默认 150 轮训练；不运行自动调参搜索。
- 随机种子：42。
- 日志：配置默认 TensorBoard，本机存储。
- 保留默认 2048 个环境、CUDA graphs、编译和 float32 设置。
- 初始化：`. ./local-env.ps1`，随后使用 `uv run --no-sync` 避免重新同步。

## 状态

已完成源码拉取、锁定依赖安装、CUDA 检查、1 轮成功启动测试、150 轮正式训练、独立评估及视频验证。

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU（8GB），驱动 617.71。
- Python 3.12.15 / Torch 2.15.0+cu132 / MuJoCo 3.16.0 / Warp 1.15.0。
- 全配置静态审计无失败；本任务所需模型和动作均已具备。
- 正式训练目录：`logs/ppo/humanoid/imitation/walk_pd/2026-12-08_23-02-50_ppo_custom_walk_pd/`。
- 最优策略：该目录的 `checkpoints/best_agent.pt`，第 145 轮。
- 可恢复训练的完整检查点：该目录的 `checkpoints/agent_iter_150.pt`。
- 配套配置和构建文件：保留该目录完整的 `run_bundle/`，不要仅移动模型文件。
- 训练样本：1,843,200 帧；纯训练约 8.02 秒，训练加评估约 23.22 秒。下载、首次编译及故障诊断另计。
- 训练内最优评估：32/32 个环境完成 300 步（10 秒），reward_mean=276.710327。
- 独立评估：450/450 步（15 秒），失败终止 0 次，正常到时截断 1 次；reward=415.656559，tracking_valid=true。
- 独立评估的 root 相对平均姿态误差 APE=0.022940 米，末端误差=0.035599 米。
- 评估使用均值动作、确定性无噪声初始状态、参考动作跟踪、原有跌倒/低奖励终止条件。这个结果证明随附行走任务，未评估其他动作或外力鲁棒性。
- 视频：`workspaces/local-walk/walk.mp4`，960×720，120fps，15 秒；已完整解码 1800 帧并检查开头、中段、结尾。
- 灰色为学习策略驱动的人形，红色为参考动作。
- 结构化结果：`workspaces/local-walk/result.json`；预览：`workspaces/local-walk/preview.jpg`。
- 修改回归验证：71 项测试通过，Ruff 检查、格式和 git diff --check 通过。

## 本机兼容修改

原版在本机 Windows/R617 驱动上实例化完整 benchmark 条件图时发生原生访问异常。最小纯 Warp 和混合 Torch/Warp 条件图测试可以通过，完整评估图直接调用驱动实例化也会崩溃；更底层原因未确定。

`src/instantmimic/train/benchmark_runner.py` 添加了 Windows 路径：捕获并保留 reset/step CUDA 图，在主机读取原有设备停止条件来调度图回放，保持提前终止及统计语义。物理、策略及 PPO 的编译和 CUDA Graph 开关保持默认值。代价是本机 benchmark 有逐步主机同步开销，不应把该运行时间当作原版条件图性能。

`tests/test_runtime_orchestration.py` 同时覆盖原有条件图和 Windows 调度路径。所有修改保留在本地，未提交或推送。

PyNvVideoCodec 原生 DLL 在本机加载失败，项目的自动选择路径使用 imageio/FFmpeg 成功编码。回放脚本的视频模式显式选择 imageio。

## 使用训练好的角色

```powershell
cd E:\GPTProject\InstantMimic
.\play-walk.ps1                 # 打开交互式 MuJoCo 窗口，关窗退出
.\play-walk.ps1 -Mode evaluate  # 重现 15 秒独立评估
.\play-walk.ps1 -Mode video     # 再录制 15 秒跟随视角视频
```

重复原始训练使用 `./train-walk.ps1`，会创建新运行，不覆盖已交付策略。

本次有限训练预算已完成；无需重新训练即可回放。后续继续本次学习应使用完整的 `agent_iter_150.pt` 和文档中的 resume 方式，并显式设置更大的迭代上限。
