[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Closed-Loop Demo Videos — OmniDreams Renderer

Multi-view camera + BEV demonstration videos of **VAST-Sim** closed-loop evaluation with the **OmniDreams** single-view 30 FPS distilled world-model renderer on scene `31e55046-8717-4b57-bd9b-5dd01edf8f97` (1920 × 824, 10 fps, H.264 MP4).

- Videos include the 3.1 s replay warm-up followed by closed-loop execution (reported durations below exclude warm-up).
- OmniDreams operates in single front-wide camera mode (`1/4` active camera slots; unused slots display `"Not recorded"`).

| Ego Model | Cameras | Closed-Loop Duration (s) | Termination | Video |
|---|---:|---:|---|---|
| Alpamayo-R1 | 1/4 | 16.533 | Time limit (no collision) | [alpamayo-r1_4views_bev.mp4](alpamayo-r1_4views_bev.mp4) |
| Alpamayo-1.5 | 1/4 | 16.100 | Collision | [alpamayo-1.5_4views_bev.mp4](alpamayo-1.5_4views_bev.mp4) |
| Alpamayo2 | 1/4 | 15.200 | Collision | [alpamayo2_4views_bev.mp4](alpamayo2_4views_bev.mp4) |
| DriveWAM | 1/4 | 16.533 | Time limit (no collision) | [drivewam_4views_bev.mp4](drivewam_4views_bev.mp4) |
| SimWAM | 1/4 | 16.533 | Time limit (no collision) | [simwam_4views_bev.mp4](simwam_4views_bev.mp4) |
| VaVAM | 1/4 | 16.533 | Time limit (no collision) | [vavam_4views_bev.mp4](vavam_4views_bev.mp4) |
