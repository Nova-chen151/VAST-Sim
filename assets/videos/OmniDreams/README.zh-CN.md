[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 闭环演示视频 — OmniDreams 渲染器

**VAST-Sim** 结合 **OmniDreams** 单视角 30 FPS 蒸馏世界模型渲染器在示例场景 `31e55046-8717-4b57-bd9b-5dd01edf8f97` 上的多视角相机 + BEV 闭环演示视频（1920 × 824，10 fps，H.264 MP4）。

- 视频包含前 3.1 s 回放预热阶段及后续闭环执行阶段（下表闭环时长不含预热阶段）。
- OmniDreams 运行在单前广角相机模式（`1/4` 相机槽位有效，其余槽位显示 `"Not recorded"`）。

| 主车模型 | 相机数 | 闭环时长 (s) | 终止状态 | 视频 |
|---|---:|---:|---|---|
| Alpamayo-R1 | 1/4 | 16.533 | 达到时限（无碰撞） | [alpamayo-r1_4views_bev.mp4](alpamayo-r1_4views_bev.mp4) |
| Alpamayo-1.5 | 1/4 | 16.100 | 碰撞终止 | [alpamayo-1.5_4views_bev.mp4](alpamayo-1.5_4views_bev.mp4) |
| Alpamayo2 | 1/4 | 15.200 | 碰撞终止 | [alpamayo2_4views_bev.mp4](alpamayo2_4views_bev.mp4) |
| DriveWAM | 1/4 | 16.533 | 达到时限（无碰撞） | [drivewam_4views_bev.mp4](drivewam_4views_bev.mp4) |
| SimWAM | 1/4 | 16.533 | 达到时限（无碰撞） | [simwam_4views_bev.mp4](simwam_4views_bev.mp4) |
| VaVAM | 1/4 | 16.533 | 达到时限（无碰撞） | [vavam_4views_bev.mp4](vavam_4views_bev.mp4) |
