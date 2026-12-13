# 展示素材说明

最新演示为 [tripod-latest.mp4](videos/tripod-latest.mp4)，9 秒、30 FPS、1 倍物理时间，当前 Contact/Steering 与三足 ARS 策略，混合地形右后腿损伤。其余视频为历史档案。

历史视频均来自本项目记录的物理轨迹，输出保持 1 倍物理时间，没有加速录像，也没有音轨。

| 文件 | 来源与范围 |
| --- | --- |
| `videos/current-v4-demo.mp4` | 历史 V4 第 3000 轮检查点。种子 317 的正式轨迹：普通行进、冲刺、坡道、碎石、混合地形各 5 秒。为代表性通过片段，不表示全部验收通过 |
| `videos/legacy-agility-4p5mps.mp4` | 早期平地快跑策略，53 秒，最高目标 4.5 m/s；不是历史 9 m/s 版本 |
| `videos/legacy-terrain-1p2mps.mp4` | 早期八类地形策略，64 秒，目标 1.2 m/s，使用较低地形参数 |
| `images/current-sprint-preview.gif` | 当前视频中的 5 秒冲刺预览；降低显示帧率与分辨率，不改变播放速度 |
| `images/leaper-model.png`、`images/leaper-back.png` | 本项目程序化角色模型的渲染图 |
| `images/terrain-catalog.png` | 当前九类复杂地形的几何预览；生成上限不等于运动能力上限 |
| `images/*storyboard.jpg` | 对应物理回放的检查画面 |

视频经过 H.264 编码以便下载，案例之间存在剪辑切换。它们不是训练过程的实时屏幕录制，也不是游戏录像。`manifest.json` 保存哈希、解码帧数、时长及当前视频的源轨迹帧区间。

完整评估及失败案例见 [result.json](../data/leaper/policies/extreme_v4/result.json)。
