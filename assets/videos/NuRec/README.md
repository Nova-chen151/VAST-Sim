[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Closed-Loop Demo Videos — NuRec Renderer

Multi-view camera + BEV demonstration videos of **VAST-Sim** closed-loop evaluation with the **NuRec** 3D neural reconstruction renderer on scene `31e55046-8717-4b57-bd9b-5dd01edf8f97` (1920 × 824, 10 fps, H.264 MP4).

- Videos include the 3.0 s replay warm-up followed by closed-loop execution (reported durations below exclude warm-up).
- Alpamayo models render 4 cameras (front-wide, cross-left, cross-right, front-tele); TransFuser uses rear-left as the fourth camera; Qwen-Drive uses 3 cameras; WAM models use front-wide only. Missing camera slots display `"Not recorded"`.

| Ego Model | Cameras | Closed-Loop Duration (s) | Termination | Video |
|---|---:|---:|---|---|
| Alpamayo-R1 | 4/4 | 16.800 | Time limit (no collision) | [alpamayo-r1_4views_bev.mp4](alpamayo-r1_4views_bev.mp4) |
| Alpamayo-1.5 | 4/4 | 16.800 | Time limit (no collision) | [alpamayo-1.5_4views_bev.mp4](alpamayo-1.5_4views_bev.mp4) |
| Alpamayo2 | 4/4 | 16.800 | Time limit (no collision) | [alpamayo2_4views_bev.mp4](alpamayo2_4views_bev.mp4) |
| Qwen-Drive SFT | 3/4 | 16.800 | Time limit (no collision) | [qwen-drive-sft_4views_bev.mp4](qwen-drive-sft_4views_bev.mp4) |
| Qwen-Drive RL | 3/4 | 16.800 | Time limit (no collision) | [qwen-drive-rl_4views_bev.mp4](qwen-drive-rl_4views_bev.mp4) |
| TransFuser | 4/4 | 16.800 | Time limit (no collision) | [transfuser_4views_bev.mp4](transfuser_4views_bev.mp4) |
| DriveWAM | 1/4 | 16.800 | Time limit (no collision) | [drivewam_4views_bev.mp4](drivewam_4views_bev.mp4) |
| SimWAM | 1/4 | 16.800 | Time limit (no collision) | [simwam_4views_bev.mp4](simwam_4views_bev.mp4) |
| VaVAM | 1/4 | 16.800 | Time limit (no collision) | [vavam_4views_bev.mp4](vavam_4views_bev.mp4) |
