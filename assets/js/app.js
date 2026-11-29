/* ==========================================================================
   VAST-Sim Project Page — Main Interactive Controller
   Zero external dependencies · Legacy-safe ES6
   ========================================================================== */

(() => {
  'use strict';

  /* ------------------------------------------------------------------------
     1. Verified Benchmark Datasets (Tables 1-4)
     ------------------------------------------------------------------------ */
  const BENCHMARKS = {
    wosac: {
      title_en: 'Closed-Loop Naturalistic Traffic Simulation (WOSAC 2025)',
      title_zh: 'WOSAC 2025 自然交通闭环仿真定量结果',
      footnote_en: 'ECoSim† uses the CAT-K backbone with history and map inputs only. Top-3 highlighted in coral (1st), blue (2nd), and purple (3rd). Click any column to sort.',
      footnote_zh: 'ECoSim† 仅使用历史轨迹与地图输入。前三名分别以珊瑚红、冰蓝、紫罗兰标出，点击列标题可排序。',
      groups: [
        { label_en: 'Method', label_zh: '方法', span: 1 },
        { label_en: 'Realism', label_zh: '真实性', span: 4 },
        { label_en: 'Safety', label_zh: '安全性', span: 2 },
        { label_en: 'Diversity', label_zh: '多样性', span: 5 },
        { label_en: 'Efficiency', label_zh: '效率', span: 1 },
      ],
      columns: [
        { key: 'method', label: 'Method', dir: 'asc', fmt: 'text' },
        { key: 'rmm', label: 'RMM ↑', dir: 'desc', digits: 4 },
        { key: 'kin', label: 'Kin. ↑', dir: 'desc', digits: 4 },
        { key: 'inter', label: 'Inter. ↑', dir: 'desc', digits: 4 },
        { key: 'map', label: 'Map ↑', dir: 'desc', digits: 4 },
        { key: 'offroad', label: 'Offroad-L ↑', dir: 'desc', digits: 4 },
        { key: 'coll', label: 'Collision-L ↑', dir: 'desc', digits: 4 },
        { key: 'apd', label: 'APD ↑', dir: 'desc', digits: 3 },
        { key: 'fpd', label: 'FPD ↑', dir: 'desc', digits: 3 },
        { key: 'sapd', label: 'sAPD ↑', dir: 'desc', digits: 3 },
        { key: 'ndr', label: 'NDR¹ᵐ ↓', dir: 'asc', digits: 3 },
        { key: 'meff', label: 'M_eff¹ᵐ ↑', dir: 'desc', digits: 3 },
        { key: 'rps', label: 'Rollout/s ↑', dir: 'desc', digits: 2 },
      ],
      rows: [
        { method: 'SMART', venue: 'NeurIPS 2024', rmm: 0.7610, kin: 0.4563, inter: 0.7946, map: 0.8918, offroad: 0.9279, coll: 0.9554, apd: 1.797, fpd: 4.738, sapd: 1.718, ndr: 50.091, meff: 1.708, rps: 3.22 },
        { method: 'CAT-K', venue: 'CVPR 2025', rmm: 0.7619, kin: 0.4603, inter: 0.7949, map: 0.8917, offroad: 0.9280, coll: 0.9555, apd: 1.753, fpd: 4.600, sapd: 1.680, ndr: 51.062, meff: 1.690, rps: 3.23 },
        { method: 'TrajTok', venue: 'ICLR 2026', rmm: 0.7625, kin: 0.4488, inter: 0.7992, map: 0.8946, offroad: 0.9302, coll: 0.9634, apd: 1.964, fpd: 5.004, sapd: 1.731, ndr: 49.866, meff: 1.631, rps: 2.53 },
        { method: 'VBD', venue: 'T-ITS 2026', rmm: 0.6784, kin: 0.4065, inter: 0.7278, map: 0.7703, offroad: 0.7646, coll: 0.8497, apd: 2.028, fpd: 5.490, sapd: 1.908, ndr: 45.655, meff: 2.316, rps: 0.15 },
        { method: 'CDPT', venue: 'AAAI 2026', rmm: 0.6789, kin: 0.4065, inter: 0.7275, map: 0.7721, offroad: 0.7669, coll: 0.8490, apd: 2.024, fpd: 5.495, sapd: 1.879, ndr: 45.561, meff: 2.298, rps: 0.15 },
        { method: 'ECoSim†', venue: 'ECCV 2026', rmm: 0.7613, kin: 0.4595, inter: 0.7949, map: 0.8904, offroad: 0.9263, coll: 0.9561, apd: 1.763, fpd: 4.607, sapd: 1.689, ndr: 50.675, meff: 1.703, rps: 3.00 },
        { method: 'UniMM', venue: 'TPAMI 2026', rmm: 0.7730, kin: 0.4867, inter: 0.8000, map: 0.9018, offroad: 0.9343, coll: 0.9514, apd: 2.982, fpd: 8.229, sapd: 2.992, ndr: 28.336, meff: 4.497, rps: 6.59 },
        { method: 'VAST-Sim', venue: 'Ours', ours: true, rmm: 0.7750, kin: 0.4755, inter: 0.8027, map: 0.9107, offroad: 0.9482, coll: 0.9585, apd: 3.354, fpd: 9.165, sapd: 3.463, ndr: 20.361, meff: 6.719, rps: 10.38 },
      ],
    },
    womd_adv: {
      title_en: 'Adversarial Scenarios on WOMD',
      title_zh: 'WOMD 对抗场景生成定量结果',
      footnote_en: 'Follows Adv-BMT protocol on WOMD. ASR measures targeted ego–adversary collisions; ATC measures unintended adversary–background collisions.',
      footnote_zh: '遵循 Adv-BMT 协议。ASR 为目标对抗成功率，ATC 为非预期背景误碰率（越低越好）。',
      groups: [
        { label_en: 'Method', label_zh: '方法', span: 1 },
        { label_en: 'Realism', label_zh: '真实性', span: 3 },
        { label_en: 'Diversity', label_zh: '多样性', span: 2 },
        { label_en: 'Adversarial', label_zh: '对抗有效性', span: 2 },
      ],
      columns: [
        { key: 'method', label: 'Method', dir: 'asc', fmt: 'text' },
        { key: 'rmm', label: 'RMM ↑', dir: 'desc', digits: 2 },
        { key: 'kin', label: 'Kin. ↑', dir: 'desc', digits: 2 },
        { key: 'map', label: 'Map ↑', dir: 'desc', digits: 2 },
        { key: 'apd', label: 'APD (m) ↑', dir: 'desc', digits: 2 },
        { key: 'fpd', label: 'FPD (m) ↑', dir: 'desc', digits: 2 },
        { key: 'asr', label: 'ASR ↑', dir: 'desc', digits: 2 },
        { key: 'atc', label: 'ATC ↓', dir: 'asc', digits: 2 },
      ],
      rows: [
        { method: 'CAT', venue: 'CoRL 2024', rmm: 0.62, kin: 0.43, map: 0.85, apd: 0.00, fpd: 0.00, asr: 0.59, atc: 0.30 },
        { method: 'SEAL', venue: 'RA-L 2025', rmm: 0.60, kin: 0.42, map: 0.76, apd: 1.94, fpd: 4.84, asr: 0.46, atc: 0.18 },
        { method: 'SAGE', venue: 'ICLR 2026', rmm: 0.64, kin: 0.40, map: 0.81, apd: 0.00, fpd: 0.00, asr: 0.17, atc: 0.31 },
        { method: 'GOOSE', venue: 'ITSC 2024', rmm: 0.51, kin: 0.40, map: 0.60, apd: 0.00, fpd: 0.00, asr: 0.38, atc: 0.53 },
        { method: 'ProSim', venue: 'CoRL 2024', rmm: 0.67, kin: 0.51, map: 0.85, apd: 0.00, fpd: 0.00, asr: 0.42, atc: 0.20 },
        { method: 'Adv-BMT', venue: 'NeurIPS 2025', rmm: 0.47, kin: 0.50, map: 0.70, apd: 1.71, fpd: 4.38, asr: 1.00, atc: 0.03 },
        { method: 'VAST-Sim', venue: 'Ours', ours: true, rmm: 0.76, kin: 0.56, map: 0.88, apd: 3.22, fpd: 8.32, asr: 0.69, atc: 0.00 },
      ],
    },
    nuscenes: {
      title_en: 'Cross-Dataset Evaluation on nuScenes',
      title_zh: 'nuScenes 跨数据集对抗场景评测',
      footnote_en: 'Follows CARS protocol: FSM / CC-JP / RSS (% preventable by reference controllers), H_crit (criticality entropy), BD+ (braking deficit %), IP (kinematic violation %).',
      footnote_zh: '遵循 CARS 协议：FSM / CC-JP / RSS 为参考控制器可规避比例，H_crit 为危险等级熵，BD+ 与 IP 越低越好。',
      groups: [
        { label_en: 'Method', label_zh: '方法', span: 1 },
        { label_en: 'Responsibility', label_zh: '责任归因', span: 3 },
        { label_en: 'Scenario Quality', label_zh: '场景质量', span: 3 },
      ],
      columns: [
        { key: 'method', label: 'Method', dir: 'asc', fmt: 'text' },
        { key: 'fsm', label: 'FSM ↑', dir: 'desc', digits: 2 },
        { key: 'ccjp', label: 'CC-JP ↑', dir: 'desc', digits: 2 },
        { key: 'rss', label: 'RSS ↑', dir: 'desc', digits: 2 },
        { key: 'hcrit', label: 'H_crit ↑', dir: 'desc', digits: 2 },
        { key: 'bd', label: 'BD+ ↓', dir: 'asc', digits: 2 },
        { key: 'ip', label: 'IP ↓', dir: 'asc', digits: 2 },
      ],
      rows: [
        { method: 'STRIVE', venue: 'CVPR 2022', fsm: 7.30, ccjp: 5.80, rss: 6.10, hcrit: 0.53, bd: 53.80, ip: 36.39 },
        { method: 'SafeSim', venue: 'ECCV 2024', fsm: 44.80, ccjp: 44.80, rss: 44.80, hcrit: 0.63, bd: 48.30, ip: 12.94 },
        { method: 'Bezier-CAT', venue: '2026', fsm: 21.10, ccjp: 36.40, rss: 15.00, hcrit: 0.26, bd: 84.10, ip: 73.08 },
        { method: 'CCFM', venue: 'ECCV 2026', fsm: 59.56, ccjp: 69.03, rss: 57.56, hcrit: 0.40, bd: 51.73, ip: 70.55 },
        { method: 'CTG++', venue: 'CoRL 2023', fsm: 45.85, ccjp: 38.97, rss: 62.18, hcrit: 0.61, bd: 57.02, ip: 77.71 },
        { method: 'Challenger', venue: '2025', fsm: 71.58, ccjp: 74.47, rss: 84.47, hcrit: 0.62, bd: 42.63, ip: 27.78 },
        { method: 'SafeMVDrive', venue: '2025', fsm: 49.58, ccjp: 51.10, rss: 63.58, hcrit: 0.22, bd: 46.21, ip: 71.85 },
        { method: 'CARS', venue: '2026', fsm: 88.70, ccjp: 79.70, rss: 97.10, hcrit: 0.80, bd: 22.50, ip: 0.04 },
        { method: 'VAST-Sim (WOMD)', venue: 'Zero-shot', ours: true, fsm: 80.23, ccjp: 74.55, rss: 78.68, hcrit: 0.87, bd: 13.38, ip: 0.17 },
        { method: 'VAST-Sim (nuScenes)', venue: 'In-domain', ours: true, fsm: 90.00, ccjp: 80.00, rss: 85.00, hcrit: 0.97, bd: 20.00, ip: 0.84 },
      ],
    },
  };

  const CLOSED_LOOP_TABLE = {
    nurec: {
      title_en: '3D Closed-Loop E2E Policy Testing — NuRec (9 Policies)',
      title_zh: 'NuRec 3D 闭环端到端策略评测（9 策略）',
      footnote_en: 'Scores (%): Replay / Naturalistic / Adversarial. Top-3 largest Naturalistic → Adversarial PDMS⋆ drops highlighted in coral, blue, and purple.',
      footnote_zh: '得分（%）：日志回放 / 自然交通 / 对抗交通。自然到对抗 PDMS⋆ 跌幅前三名以珊瑚红、冰蓝、紫罗兰标出。',
      rows: [
        { id: 'alpamayo-1.5', policy: 'Alpamayo 1.5', fam: 'Reasoning VLA', cams: '4/4', dur: '16.8s', pdms: [81.16, 77.16, 36.64], drop: 52.5, dropRank: 1, nc: [93.42, 89.61, 53.85], dac: [96.72, 95.74, 96.44], ep: [87.17, 83.64, 52.66], ttc: [93.42, 89.61, 52.56], comf: [81.58, 88.31, 89.74], video: 'assets/videos/nurec/alpamayo-1.5_4views_bev.mp4' },
        { id: 'alpamayo2', policy: 'Alpamayo 2', fam: 'Reasoning VLA', cams: '4/4', dur: '16.8s', pdms: [82.57, 72.13, 42.15], drop: 41.6, dropRank: 0, nc: [94.87, 83.12, 59.21], dac: [96.78, 97.84, 97.31], ep: [82.68, 79.13, 52.69], ttc: [96.15, 88.31, 69.74], comf: [79.49, 80.52, 84.21], video: 'assets/videos/nurec/alpamayo2_4views_bev.mp4' },
        { id: 'alpamayo-r1', policy: 'Alpamayo-R1', fam: 'Reasoning VLA', cams: '4/4', dur: '16.8s', pdms: [81.15, 70.86, 45.32], drop: 36.0, dropRank: 0, nc: [92.11, 81.08, 61.25], dac: [98.01, 97.26, 97.13], ep: [85.58, 78.58, 54.09], ttc: [93.42, 89.19, 66.25], comf: [82.89, 83.78, 85.00], video: 'assets/videos/nurec/alpamayo-r1_4views_bev.mp4' },
        { id: 'drivewam', policy: 'DriveWAM', fam: 'World-Action Model', cams: '1/4', dur: '16.8s', pdms: [54.94, 51.84, 26.17], drop: 49.5, dropRank: 2, nc: [75.95, 64.10, 39.47], dac: [93.61, 93.61, 93.69], ep: [64.80, 67.82, 45.46], ttc: [70.89, 78.21, 57.89], comf: [94.94, 97.44, 97.37], video: 'assets/videos/nurec/drivewam_4views_bev.mp4' },
        { id: 'qwen-drive-rl', policy: 'Qwen-Drive-RL', fam: 'Reasoning VLA', cams: '3/4', dur: '16.8s', pdms: [57.05, 53.06, 34.30], drop: 35.4, dropRank: 0, nc: [81.58, 69.74, 50.65], dac: [95.83, 94.41, 94.18], ep: [55.16, 60.30, 40.00], ttc: [77.63, 73.68, 75.32], comf: [84.21, 85.53, 85.71], video: 'assets/videos/nurec/qwen-drive-rl_4views_bev.mp4' },
        { id: 'qwen-drive-sft', policy: 'Qwen-Drive-SFT', fam: 'Reasoning VLA', cams: '3/4', dur: '16.8s', pdms: [69.14, 53.83, 27.89], drop: 48.2, dropRank: 3, nc: [87.18, 67.11, 39.47], dac: [94.00, 93.62, 95.96], ep: [75.54, 71.25, 43.11], ttc: [82.05, 76.32, 61.84], comf: [89.74, 88.16, 92.11], video: 'assets/videos/nurec/qwen-drive-sft_4views_bev.mp4' },
        { id: 'simwam', policy: 'SimWAM', fam: 'World-Action Model', cams: '1/4', dur: '16.8s', pdms: [61.09, 56.84, 29.72], drop: 47.7, dropRank: 0, nc: [84.42, 72.37, 45.45], dac: [96.14, 94.59, 95.30], ep: [63.54, 66.49, 39.73], ttc: [75.32, 81.58, 66.23], comf: [79.22, 77.63, 85.71], video: 'assets/videos/nurec/simwam_4views_bev.mp4' },
        { id: 'transfuser', policy: 'TransFuser', fam: 'Sensor-Fusion E2E', cams: '4/4', dur: '16.8s', pdms: [57.84, 56.61, 48.84], drop: 13.7, dropRank: 0, nc: [93.67, 85.53, 79.22], dac: [97.26, 97.02, 96.99], ep: [27.52, 33.14, 25.30], ttc: [86.08, 88.16, 81.82], comf: [82.28, 84.21, 83.12], video: 'assets/videos/nurec/transfuser_4views_bev.mp4' },
        { id: 'vavam', policy: 'VaVAM', fam: 'World-Action Model', cams: '1/4', dur: '16.8s', pdms: [34.70, 29.90, 20.08], drop: 32.8, dropRank: 0, nc: [65.82, 54.05, 38.16], dac: [90.37, 89.62, 93.13], ep: [57.63, 63.86, 46.36], ttc: [59.49, 58.11, 52.63], comf: [22.78, 21.62, 23.68], video: 'assets/videos/nurec/vavam_4views_bev.mp4' },
      ],
    },
    omnidreams: {
      title_en: '3D Closed-Loop E2E Policy Testing — OmniDreams (6 Policies)',
      title_zh: 'OmniDreams 3D 闭环端到端策略评测（6 策略）',
      footnote_en: '30 FPS distilled front-wide world-model renderer. Scores (%): Replay / Naturalistic / Adversarial.',
      footnote_zh: '30 FPS 蒸馏前广角世界模型渲染后端。得分（%）：日志回放 / 自然交通 / 对抗交通。',
      rows: [
        { id: 'alpamayo-1.5', policy: 'Alpamayo 1.5', fam: 'Reasoning VLA', cams: '1/4', dur: '16.1s', pdms: [46.89, 43.14, 33.19], drop: 23.1, dropRank: 3, nc: [69.62, 61.84, 49.35], dac: [89.85, 90.67, 89.52], ep: [51.84, 51.87, 45.87], ttc: [97.47, 96.05, 97.40], comf: [94.94, 100.00, 100.00], video: 'assets/videos/omnidreams/alpamayo-1.5_4views_bev.mp4' },
        { id: 'alpamayo2', policy: 'Alpamayo 2', fam: 'Reasoning VLA', cams: '1/4', dur: '15.2s', pdms: [62.04, 56.92, 41.29], drop: 27.5, dropRank: 1, nc: [77.22, 66.67, 51.90], dac: [95.99, 96.47, 96.03], ep: [65.31, 67.62, 57.02], ttc: [98.73, 97.44, 100.00], comf: [100.00, 100.00, 100.00], video: 'assets/videos/omnidreams/alpamayo2_4views_bev.mp4' },
        { id: 'alpamayo-r1', policy: 'Alpamayo-R1', fam: 'Reasoning VLA', cams: '1/4', dur: '16.5s', pdms: [51.79, 42.90, 37.79], drop: 11.9, dropRank: 0, nc: [65.79, 54.79, 50.63], dac: [94.00, 92.02, 92.88], ep: [60.60, 64.99, 53.36], ttc: [96.05, 95.89, 98.73], comf: [100.00, 98.63, 98.73], video: 'assets/videos/omnidreams/alpamayo-r1_4views_bev.mp4' },
        { id: 'drivewam', policy: 'DriveWAM', fam: 'World-Action Model', cams: '1/4', dur: '16.5s', pdms: [55.54, 54.44, 48.22], drop: 11.4, dropRank: 0, nc: [83.75, 77.33, 67.95], dac: [95.65, 97.87, 98.14], ep: [38.78, 44.29, 36.42], ttc: [93.75, 96.00, 93.59], comf: [86.25, 85.33, 80.77], video: 'assets/videos/omnidreams/drivewam_4views_bev.mp4' },
        { id: 'simwam', policy: 'SimWAM', fam: 'World-Action Model', cams: '1/4', dur: '16.5s', pdms: [41.18, 37.12, 27.52], drop: 25.9, dropRank: 2, nc: [49.35, 46.48, 34.62], dac: [96.25, 94.54, 95.34], ep: [73.32, 67.17, 54.20], ttc: [96.10, 94.37, 97.44], comf: [94.81, 95.77, 93.59], video: 'assets/videos/omnidreams/simwam_4views_bev.mp4' },
        { id: 'vavam', policy: 'VaVAM', fam: 'World-Action Model', cams: '1/4', dur: '16.5s', pdms: [22.05, 17.06, 15.75], drop: 7.7, dropRank: 0, nc: [36.25, 25.97, 26.58], dac: [89.90, 88.02, 89.83], ep: [49.26, 52.76, 46.02], ttc: [97.50, 98.70, 96.20], comf: [37.50, 36.36, 36.71], video: 'assets/videos/omnidreams/vavam_4views_bev.mp4' },
      ],
    },
  };

  const ADV_CASES = {
    vehicle: [
      { title_en: 'Freeway side contact', title_zh: '高速公路侧向切入碰撞', src: 'assets/videos/adversarial/gt_g1_vehicle_01_5399ded6fcd18746.mp4' },
      { title_en: 'Side contact near a crosswalk', title_zh: '斑马线附近侧向冲突', src: 'assets/videos/adversarial/gt_g1_vehicle_02_6d51f78f80b767ac.mp4' },
      { title_en: 'Side contact through a bend', title_zh: '弯道行驶侧向侵入', src: 'assets/videos/adversarial/gt_g1_vehicle_03_bbc57c3a345ebd5c.mp4' },
      { title_en: 'Angled contact at a roadside access', title_zh: '路侧出入口斜向切入', src: 'assets/videos/adversarial/gt_g1_vehicle_04_7143a75ed2fa2c82.mp4' },
    ],
    pedestrian: [
      { title_en: 'Ego enters an occupied crosswalk 1', title_zh: '自车驶入有行人的斑马线（1）', src: 'assets/videos/adversarial/gt_g1_pedestrian_01_357d5a7318fd956a.mp4' },
      { title_en: 'Ego enters an occupied crosswalk 2', title_zh: '自车驶入有行人的斑马线（2）', src: 'assets/videos/adversarial/gt_g1_pedestrian_02_e432218f602c9f1a.mp4' },
    ],
  };

  const ADV_CL_CASES = [
    { title_en: 'Highway lane cut-in', title_zh: '高速车道对抗切入', src: 'assets/videos/closed_loop/closed_loop_3bc08389.mp4' },
    { title_en: 'Intersection crossing conflict', title_zh: '交叉路口横穿冲突', src: 'assets/videos/closed_loop/closed_loop_7652eb53.mp4' },
    { title_en: 'Close adjacent lane cut-in', title_zh: '近距邻车道突然并入', src: 'assets/videos/closed_loop/closed_loop_71473118.mp4' },
    { title_en: 'Urban multilane cut-in', title_zh: '城市多车道动态切入', src: 'assets/videos/closed_loop/closed_loop_6140cba2.mp4' },
  ];

  /* ------------------------------------------------------------------------
     2. Bilingual Dictionary (EN / 中文)
     ------------------------------------------------------------------------ */
  const I18N = {
    en: {
      nav_overview: 'Overview', nav_method: 'Method', nav_benchmarks: 'Benchmarks', nav_scenarios: 'Scenarios', nav_closed_loop: '3D Closed-Loop', nav_code: 'Code ↗',
      lang_btn: '中文', theme_dark: 'Dark', theme_light: 'Light',
      hero_title: 'From realistic to adversarial. <span class="dim">Diverse traffic scenarios for end-to-end driving.</span>',
      cta_scenarios: 'Explore Scenarios', cta_closed_loop: '3D Closed-Loop', cta_benchmarks: 'Benchmarks', cta_code: 'GitHub Code', cta_checkpoints: 'Checkpoints', cta_paper: 'Paper (Coming Soon)',
      h_overview: 'Realistic traffic prior.<span class="dim">Diverse adversarial stress.</span>',
      tldr_title: 'TL;DR · Two-Stage Prior-Constrained Adversarial Alignment',
      tldr_1: '<strong>Interactive Mamba Flow Prior:</strong> Compact 4.38M bidirectional Mamba flow model with MHE and EA generates realistic, diverse multi-agent traffic at 10.38 rollouts/s.',
      tldr_2: '<strong>Interaction Diversity-Aware GRPO (IDA-GRPO):</strong> Asymmetric self-play pairs avoidability-guided adversarial rewards with ego-relative interaction novelty and KL anchoring to prevent mode collapse.',
      tldr_3: '<strong>3D Closed-Loop E2E Testbed:</strong> Built on AlpaSim with NuRec and OmniDreams backends, exposing up to <strong>52.5% PDMS⋆ degradation</strong> across 9 modern E2E policies.',
      h_abstract: 'Abstract',
      abs_p1: 'End-to-end autonomous driving models rely on safety-critical traffic interactions to reveal hidden policy failures, yet collecting long-tailed hazards in the real world is prohibitively expensive. Existing adversarial generators suffer from an inherent <strong>realism–diversity–attack-effectiveness trilemma</strong>: optimizing for collision success collapses interaction diversity, whereas strictly preserving naturalistic behavior weakens failure exposure.',
      abs_p2: 'We propose <strong>VAST-Sim</strong>, a two-stage prior-constrained adversarial alignment paradigm that decouples naturalistic flow prior learning from diversity-preserving adversarial adaptation via IDA-GRPO. Experiments on <strong>Waymo (WOMD / WOSAC)</strong>, <strong>nuScenes</strong>, and <strong>3D closed-loop simulation</strong> (NuRec &amp; OmniDreams) demonstrate a balanced Pareto frontier while uncovering sharp E2E policy vulnerabilities.',
      fig1_cap: '<strong>Pareto Frontier.</strong> IDA-GRPO lifts ASR from 0.06 → 0.69 while preserving 0.76 RMM and 3.22 m APD.',
      h_method: 'One compact flow prior.<span class="dim">Aligned for adversarial diversity.</span>',
      st1_h: 'Interactive Flow Prior',
      st1_p: 'Causal temporal Mamba + map-agent & agent-agent attention encode scene context; a bidirectional Mamba flow decoder with MHE and EA samples joint actions via 8-step Heun integration.',
      st2_h: 'IDA-GRPO Alignment',
      st2_p: 'Asymmetric self-play freezes ego & background agents while optimizing only the adversarial decoder with avoidability rewards, ego-relative novelty, and KL regularization.',
      st3_h: '3D Closed-Loop Testing',
      st3_p: 'Feasibility-checked 2D trajectories lift into 3D poses inside AlpaSim, rendered via NuRec 3DGS or OmniDreams to stress-test VLAs, World-Action Models, and Sensor-Fusion policies.',
      h_bench: 'Balanced on the Pareto front.<span class="dim">Verified across four benchmarks.</span>',
      tab_wosac: 'WOSAC Naturalistic', tab_womd: 'WOMD Adversarial', tab_nusc: 'nuScenes Transfer', tab_nurec: '3D NuRec E2E', tab_omni: '3D OmniDreams E2E',
      search_ph: 'Filter method or policy...', reset_btn: 'Reset',
      rank_1st: '1st', rank_2nd: '2nd', rank_3rd: '3rd',
      h_scen: 'From naturalistic to adversarial.<span class="dim">Diverse traffic behaviors across topologies.</span>',
      adv_h: 'Adversarial Multi-Mode Diversity (Recorded GT vs. 4× G1)',
      adv_tab_veh: 'Vehicle–Vehicle (4)', adv_tab_ped: 'Vehicle–Pedestrian (2)',
      view_all_btn: 'Show All Clips', view_single_btn: 'Single Focus',
      nat_h: 'Naturalistic Traffic Prior (8 Topologies)',
      play_all: 'Play All', pause_all: 'Pause All',
      f_all: 'All (8)', f_hwy: 'Highway (3)', f_junc: 'Junctions (2)', f_rnd: 'Roundabouts (3)',
      div_h: 'Qualitative Trajectory Diversity Across 8 Models',
      h_cl: 'From 2D rollouts to 3D vision.<span class="dim">Nine policies under closed-loop stress.</span>',
      cl_adv_h: 'Adversarial 3D Closed-Loop Encounters',
      cl_pol_h: 'Multi-Policy & Dual-Renderer Explorer (NuRec vs. OmniDreams)',
      compare_toggle: 'Compare Mode',
      h_eco: 'Open-source ecosystem.<span class="dim">Acknowledgements.</span>',
      footer_desc: 'Prior-constrained adversarial traffic scenario generation for end-to-end autonomous driving testing.',
      footer_sec: 'Sections', footer_res: 'Resources', footer_logo_lbl: 'Logo:', back_top: 'Back to top ↑',
      footer_visitors: 'Visitors', footer_views: 'Views',
    },
    zh: {
      nav_overview: '概览', nav_method: '方法', nav_benchmarks: '榜单', nav_scenarios: '场景', nav_closed_loop: '3D 闭环', nav_code: '代码 ↗',
      lang_btn: 'EN', theme_dark: '暗黑', theme_light: '亮色',
      hero_title: '从自然到对抗。<span class="dim">面向端到端自动驾驶的多样化交通测试。</span>',
      cta_scenarios: '探索交互场景', cta_closed_loop: '3D 闭环演示', cta_benchmarks: '查看榜单', cta_code: 'GitHub 代码', cta_checkpoints: '权重指南', cta_paper: '论文（即将公开）',
      h_overview: '高真实自然流先验。<span class="dim">多样化对抗压力测试。</span>',
      tldr_title: '核心亮点 · 两阶段先验约束对抗对齐范式',
      tldr_1: '<strong>交互 Mamba 流先验：</strong>仅 4.38M 参数的双向 Mamba 流模型结合 MHE 与 EA，以 10.38 联合推演/秒生成高真实、多模态自然交通。',
      tldr_2: '<strong>交互多样性感知 GRPO（IDA-GRPO）：</strong>非对称自博弈融合参考制动可规避奖励、自车相对新颖度与 KL 锚定，防止对抗模式坍缩。',
      tldr_3: '<strong>3D 闭环端到端评测平台：</strong>基于 AlpaSim 集成 NuRec 与 OmniDreams 双后端，在 9 类前沿端到端策略上揭示最高 <strong>52.5% PDMS⋆ 跌幅</strong>。',
      h_abstract: '摘要',
      abs_p1: '端到端自动驾驶模型的安全性验证依赖安全关键型交通交互，但真实世界长尾危险事件采集成本极高。现有对抗交通生成方法面临<strong>真实性—多样性—攻击有效性三难困境</strong>：追求高碰撞率会导致交互模式坍缩，而严格保持自然分布又难以充分暴露策略缺陷。',
      abs_p2: '我们提出两阶段先验约束对抗对齐框架 <strong>VAST-Sim</strong>，将自然流先验学习与 IDA-GRPO 多样性对抗对齐解耦。在 <strong>Waymo（WOMD / WOSAC）</strong>、<strong>nuScenes</strong> 与 <strong>3D 闭环仿真</strong>（NuRec 与 OmniDreams）上的实验验证了其在帕累托前沿的均衡优势与策略漏洞发掘能力。',
      fig1_cap: '<strong>帕累托前沿。</strong>IDA-GRPO 将攻击成功率从 0.06 提升至 0.69，同时保持 0.76 RMM 与 3.22 m APD。',
      h_method: '紧凑自然流先验。<span class="dim">多样性约束对抗对齐。</span>',
      st1_h: '交互流先验学习',
      st1_p: '因果时间 Mamba 结合地图-智能体与智能体间注意力编码场景上下文；双向 Mamba 流解码器通过 MHE 与 EA 配合 8 步 Heun 积分联合采样。',
      st2_h: 'IDA-GRPO 对抗对齐',
      st2_p: '非对称自博弈冻结自车与背景车，仅微调对抗解码器，融合可规避性奖励、自车相对交互新颖度与 KL 正则化。',
      st3_h: '3D 闭环策略评测',
      st3_p: '通过运动学校验的 2D 轨迹映射为 AlpaSim 3D 位姿，经 NuRec 或 OmniDreams 渲染闭环测试 VLA、世界动作模型与融合策略。',
      h_bench: '帕累托前沿均衡领先。<span class="dim">四大基准全面验证。</span>',
      tab_wosac: 'WOSAC 自然仿真', tab_womd: 'WOMD 对抗生成', tab_nusc: 'nuScenes 跨库迁移', tab_nurec: '3D NuRec 闭环', tab_omni: '3D OmniDreams 闭环',
      search_ph: '搜索方法或策略...', reset_btn: '重置',
      rank_1st: '第 1 名', rank_2nd: '第 2 名', rank_3rd: '第 3 名',
      h_scen: '从自然交通到多样对抗。<span class="dim">覆盖多类道路拓扑与冲突模式。</span>',
      adv_h: '对抗多模态多样性（真实日志 GT vs. 4 组 G1）',
      adv_tab_veh: '车—车对抗（4）', adv_tab_ped: '车—行人对抗（2）',
      view_all_btn: '展开全部视频', view_single_btn: '单场景聚焦',
      nat_h: '自然交通先验（8 类道路拓扑）',
      play_all: '全部播放', pause_all: '全部暂停',
      f_all: '全部（8）', f_hwy: '高速（3）', f_junc: '路口（2）', f_rnd: '环岛与泊车（3）',
      div_h: '8 模型轨迹多样性定性对比（64 次采样）',
      h_cl: '从 2D 推演到 3D 视觉。<span class="dim">九类端到端策略闭环实测。</span>',
      cl_adv_h: '3D 闭环对抗冲突场景',
      cl_pol_h: '多策略 × 双渲染后端闭环浏览器（NuRec vs. OmniDreams）',
      compare_toggle: '双视频对比',
      h_eco: '开源生态。<span class="dim">项目致谢。</span>',
      footer_desc: '面向端到端自动驾驶测试的先验约束对抗交通场景生成框架。',
      footer_sec: '导航', footer_res: '资源', footer_logo_lbl: 'Logo：', back_top: '返回顶部 ↑',
      footer_visitors: '访客数', footer_views: '总浏览量',
    },
  };

  /* ------------------------------------------------------------------------
     3. State & Helpers
     ------------------------------------------------------------------------ */
  const state = {
    lang: localStorage.getItem('vast_lang') || 'en',
    theme: localStorage.getItem('vast_theme') || 'light',
    logoStyle: localStorage.getItem('vast_logo_style') || 'glacial',
    benchTab: 'wosac',
    benchSearch: '',
    benchSort: { key: null, dir: null },
    advCategory: 'vehicle',
    advCaseIdx: 0,
    advViewAll: false,
    natFilter: 'all',
    natAllPlaying: false,
    clAdvIdx: 0,
    renderer: 'nurec',
    policyId: 'alpamayo-r1',
    compareMode: false,
    compareRenderer: 'omnidreams',
    comparePolicyId: 'alpamayo-r1',
  };

  const PLAY_ICON_SVG = '<svg class="btn-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M6.5 4.8a1.2 1.2 0 0 1 1.82-1.03l11.2 7.2a1.2 1.2 0 0 1 0 2.06l-11.2 7.2A1.2 1.2 0 0 1 6.5 19.2V4.8Z"/></svg>';
  const PAUSE_ICON_SVG = '<svg class="btn-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5.5" y="4" width="4.5" height="16" rx="1.4"/><rect x="14" y="4" width="4.5" height="16" rx="1.4"/></svg>';

  function setPlayButtonState(btn, isPlaying, label) {
    if (!btn) return;
    btn.innerHTML = `${isPlaying ? PAUSE_ICON_SVG : PLAY_ICON_SVG}<span>${label}</span>`;
  }

  function onEl(id, ev, fn) {
    const el = document.getElementById(id);
    if (el) el.addEventListener(ev, fn);
  }

  function getLogoPath(forDarkSurface) {
    if (state.logoStyle === 'lidar') {
      return forDarkSurface ? 'assets/logo/vast_sim_logo_lidar_dark.svg' : 'assets/logo/vast_sim_logo_lidar.svg';
    }
    return forDarkSurface ? 'assets/logo/vast_sim_logo_dark.svg' : 'assets/logo/vast_sim_logo.svg';
  }

  function syncLogos(forceReplay) {
    const isDark = state.theme === 'dark';
    const basePath = getLogoPath(isDark);
    const heroTarget = forceReplay ? basePath + '?r=' + Date.now() : basePath;

    const heroLogo = document.getElementById('hero-logo');
    const heroCurr = heroLogo ? (heroLogo.getAttribute('src') || '').split('?')[0] : '';
    if (heroLogo && (forceReplay || heroCurr !== basePath)) {
      heroLogo.setAttribute('src', heroTarget);
    }
    const navLogo = document.getElementById('nav-logo');
    if (navLogo && (forceReplay || navLogo.getAttribute('src') !== basePath)) {
      navLogo.setAttribute('src', basePath);
    }
    const footerLogo = document.getElementById('footer-logo');
    if (footerLogo && (forceReplay || footerLogo.getAttribute('src') !== basePath)) {
      footerLogo.setAttribute('src', basePath);
    }

    document.querySelectorAll('[data-logo-style]').forEach(btn => {
      btn.classList.toggle('is-active', btn.dataset.logoStyle === state.logoStyle);
    });
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('vast_theme', theme);
    const themeLabel = document.getElementById('theme-label');
    const themeIcon = document.getElementById('theme-icon');
    if (themeLabel) themeLabel.textContent = theme === 'dark' ? I18N[state.lang].theme_light : I18N[state.lang].theme_dark;
    if (themeIcon) {
      themeIcon.innerHTML = theme === 'dark'
        ? '<circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>'
        : '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>';
    }
    syncLogos(false);
  }

  function applyLanguage(lang) {
    state.lang = lang;
    localStorage.setItem('vast_lang', lang);
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    const dict = I18N[lang];
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const k = el.dataset.i18n;
      if (dict[k] !== undefined) el.textContent = dict[k];
    });
    document.querySelectorAll('[data-i18n-html]').forEach(el => {
      const k = el.dataset.i18nHtml;
      if (dict[k] !== undefined) el.innerHTML = dict[k];
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      const k = el.dataset.i18nPlaceholder;
      if (dict[k] !== undefined) el.setAttribute('placeholder', dict[k]);
    });
    const themeLabel = document.getElementById('theme-label');
    if (themeLabel) themeLabel.textContent = state.theme === 'dark' ? dict.theme_light : dict.theme_dark;
    const playAllBtn = document.getElementById('nat-play-all');
    if (playAllBtn) setPlayButtonState(playAllBtn, state.natAllPlaying, state.natAllPlaying ? dict.pause_all : dict.play_all);
    const advAllBtn = document.getElementById('adv-view-all-btn');
    if (advAllBtn) advAllBtn.textContent = state.advViewAll ? dict.view_single_btn : dict.view_all_btn;

    renderBenchmarkTable();
    renderAdvCases();
    if (advSync) advSync.refreshUI();
    renderClAdvCases();
    renderPolicyStudio();
  }

  /* ------------------------------------------------------------------------
     4. Interactive Benchmark Leaderboards
     ------------------------------------------------------------------------ */
  function computeTop3Map(rows, columns) {
    const map = {};
    columns.forEach(col => {
      if (col.fmt === 'text') return;
      const rankedIndices = rows
        .map((r, i) => ({ i, v: r[col.key] }))
        .sort((a, b) => (col.dir === 'desc' ? b.v - a.v : a.v - b.v));
      const cleanRanks = {};
      rankedIndices.slice(0, 3).forEach((item, rankIdx) => { cleanRanks[item.i] = rankIdx + 1; });
      map[col.key] = cleanRanks;
    });
    return map;
  }

  function renderBenchmarkTable() {
    const thead = document.getElementById('bench-thead');
    const tbody = document.getElementById('bench-tbody');
    const titleEl = document.getElementById('bench-table-title');
    const footEl = document.getElementById('bench-footnote');
    if (!thead || !tbody) return;

    const isZh = state.lang === 'zh';
    const q = state.benchSearch.trim().toLowerCase();

    if (state.benchTab === 'nurec' || state.benchTab === 'omnidreams') {
      const ds = CLOSED_LOOP_TABLE[state.benchTab];
      titleEl.textContent = isZh ? ds.title_zh : ds.title_en;
      footEl.textContent = isZh ? ds.footnote_zh : ds.footnote_en;
      const cols = [
        { key: 'policy', label: isZh ? '端到端策略' : 'End-to-End Policy', dir: 'asc' },
        { key: 'fam', label: isZh ? '范式' : 'Family', dir: 'asc' },
        { key: 'pdms_adv', label: 'PDMS⋆ ↑ (Rep / Nat / Adv)', dir: 'desc' },
        { key: 'drop', label: isZh ? '跌幅' : 'Drop', dir: 'desc' },
        { key: 'nc_adv', label: 'NC ↑', dir: 'desc' },
        { key: 'dac_adv', label: 'DAC ↑', dir: 'desc' },
        { key: 'ep_adv', label: 'EP ↑', dir: 'desc' },
        { key: 'ttc_adv', label: 'TTC ↑', dir: 'desc' },
        { key: 'comf_adv', label: 'Comfort ↑', dir: 'desc' },
      ];
      thead.innerHTML = '<tr class="col-row">' + cols.map(c => {
        const sorted = state.benchSort.key === c.key;
        const ind = sorted ? (state.benchSort.dir === 'asc' ? '▲' : '▼') : '⇅';
        return `<th class="is-sortable ${sorted ? 'is-sorted' : ''}" data-sort-key="${c.key}" data-default-dir="${c.dir}">${c.label}<span class="sort-ind">${ind}</span></th>`;
      }).join('') + '</tr>';

      let items = ds.rows.map(r => Object.assign({}, r, {
        pdms_adv: r.pdms[2], nc_adv: r.nc[2], dac_adv: r.dac[2], ep_adv: r.ep[2], ttc_adv: r.ttc[2], comf_adv: r.comf[2],
      })).filter(r => !q || r.policy.toLowerCase().includes(q) || r.fam.toLowerCase().includes(q));

      if (state.benchSort.key) {
        const sk = state.benchSort.key, sd = state.benchSort.dir;
        items.sort((a, b) => typeof a[sk] === 'string'
          ? (sd === 'asc' ? a[sk].localeCompare(b[sk]) : b[sk].localeCompare(a[sk]))
          : (sd === 'asc' ? a[sk] - b[sk] : b[sk] - a[sk]));
      }
      const fmtTriple = arr => `<span class="triple-val">${arr[0].toFixed(2)}<span class="v-sep">/</span>${arr[1].toFixed(2)}<span class="v-sep">/</span><span class="v-adv">${arr[2].toFixed(2)}</span></span>`;
      tbody.innerHTML = items.map(r => `
        <tr>
          <td><strong>${r.policy}</strong></td>
          <td style="text-align:left;color:var(--ink-muted);">${r.fam}</td>
          <td>${fmtTriple(r.pdms)}</td>
          <td><span class="drop-badge ${r.dropRank ? 'drop-' + r.dropRank : ''}">↓ ${r.drop.toFixed(1)}%</span></td>
          <td>${fmtTriple(r.nc)}</td><td>${fmtTriple(r.dac)}</td><td>${fmtTriple(r.ep)}</td><td>${fmtTriple(r.ttc)}</td><td>${fmtTriple(r.comf)}</td>
        </tr>
      `).join('') || `<tr><td colspan="${cols.length}" style="text-align:center;padding:22px;color:var(--ink-muted);">No matching policies</td></tr>`;
      bindSortHeaders();
      return;
    }

    const cfg = BENCHMARKS[state.benchTab];
    titleEl.textContent = isZh ? cfg.title_zh : cfg.title_en;
    footEl.textContent = isZh ? cfg.footnote_zh : cfg.footnote_en;
    const top3 = computeTop3Map(cfg.rows, cfg.columns);

    const groupRow = '<tr class="group-row">' + cfg.groups.map(g => `<th colspan="${g.span}">${isZh ? g.label_zh : g.label_en}</th>`).join('') + '</tr>';
    const colRow = '<tr class="col-row">' + cfg.columns.map(c => {
      const sorted = state.benchSort.key === c.key;
      const ind = sorted ? (state.benchSort.dir === 'asc' ? '▲' : '▼') : '⇅';
      return `<th class="is-sortable ${sorted ? 'is-sorted' : ''}" data-sort-key="${c.key}" data-default-dir="${c.dir}">${c.label}<span class="sort-ind">${ind}</span></th>`;
    }).join('') + '</tr>';
    thead.innerHTML = groupRow + colRow;

    let indexed = cfg.rows.map((row, origIdx) => ({ row, origIdx }))
      .filter(({ row }) => !q || row.method.toLowerCase().includes(q) || (row.venue && row.venue.toLowerCase().includes(q)));

    if (state.benchSort.key) {
      const sk = state.benchSort.key, sd = state.benchSort.dir;
      indexed.sort((a, b) => typeof a.row[sk] === 'string'
        ? (sd === 'asc' ? a.row[sk].localeCompare(b.row[sk]) : b.row[sk].localeCompare(a.row[sk]))
        : (sd === 'asc' ? a.row[sk] - b.row[sk] : b.row[sk] - a.row[sk]));
    }

    tbody.innerHTML = indexed.map(({ row, origIdx }) => `
      <tr class="${row.ours ? 'is-ours' : ''}">
        ${cfg.columns.map(c => {
          if (c.fmt === 'text') {
            return `<td><span class="method-cell"><span>${row.method}</span>${row.ours ? `<span class="ours-pill">${row.venue || 'Ours'}</span>` : (row.venue ? `<span class="venue-tag">${row.venue}</span>` : '')}</span></td>`;
          }
          const rank = top3[c.key] ? top3[c.key][origIdx] : 0;
          return `<td class="${rank ? 'rank-' + rank : ''}">${row[c.key].toFixed(c.digits)}</td>`;
        }).join('')}
      </tr>
    `).join('') || `<tr><td colspan="${cfg.columns.length}" style="text-align:center;padding:22px;color:var(--ink-muted);">No matching methods</td></tr>`;
    bindSortHeaders();
  }

  function bindSortHeaders() {
    document.querySelectorAll('#bench-thead th.is-sortable').forEach(th => {
      th.addEventListener('click', () => {
        const key = th.dataset.sortKey;
        const defDir = th.dataset.defaultDir || 'desc';
        state.benchSort = state.benchSort.key === key
          ? { key, dir: state.benchSort.dir === 'desc' ? 'asc' : 'desc' }
          : { key, dir: defDir };
        renderBenchmarkTable();
      });
    });
  }

  /* ------------------------------------------------------------------------
     5. Sync Bar Helper & Video Studios
     ------------------------------------------------------------------------ */
  function attachSyncBar(cfg) {
    const playBtn = document.getElementById(cfg.playBtnId);
    const slider = document.getElementById(cfg.sliderId);
    const timeLabel = document.getElementById(cfg.timeId);
    const speedBtns = document.querySelectorAll(`[data-speed-group="${cfg.speedGroup}"]`);
    let currentRate = 1;
    let dragging = false;
    const getVids = () => cfg.getVideos().filter(Boolean);

    function refreshUI() {
      const vids = getVids();
      const primary = vids[0];
      if (!primary) return;
      const anyPlaying = vids.some(v => !v.paused);
      if (playBtn) {
        const label = anyPlaying
          ? (state.lang === 'zh' ? '暂停' : 'Pause')
          : (state.lang === 'zh' ? '播放' : 'Play');
        setPlayButtonState(playBtn, anyPlaying, label);
      }
      if (!dragging && slider && primary.duration && isFinite(primary.duration)) {
        slider.max = primary.duration.toFixed(2);
        slider.value = primary.currentTime.toFixed(2);
        if (timeLabel) timeLabel.textContent = primary.currentTime.toFixed(1) + 's / ' + primary.duration.toFixed(1) + 's';
      }
    }

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        const vids = getVids();
        if (vids.some(v => !v.paused)) vids.forEach(v => v.pause());
        else vids.forEach(v => { v.muted = true; v.playbackRate = currentRate; v.play().catch(() => {}); });
        refreshUI();
      });
    }
    if (slider) {
      slider.addEventListener('input', () => {
        dragging = true;
        const t = parseFloat(slider.value);
        getVids().forEach(v => { if (isFinite(v.duration)) v.currentTime = Math.min(t, v.duration); });
        if (timeLabel) timeLabel.textContent = t.toFixed(1) + 's';
      });
      slider.addEventListener('change', () => { dragging = false; refreshUI(); });
    }
    speedBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        currentRate = parseFloat(btn.dataset.rate);
        speedBtns.forEach(b => b.classList.toggle('is-active', b === btn));
        getVids().forEach(v => { v.playbackRate = currentRate; });
      });
    });

    function bindVideoEvents(v) {
      if (!v || v.dataset.syncBound) return;
      v.dataset.syncBound = '1';
      v.addEventListener('timeupdate', refreshUI);
      v.addEventListener('loadedmetadata', refreshUI);
      v.addEventListener('play', refreshUI);
      v.addEventListener('pause', refreshUI);
    }

    return { refreshUI, bindVideoEvents, applyRate: v => { if (v) v.playbackRate = currentRate; } };
  }

  function renderAdvCases() {
    const list = ADV_CASES[state.advCategory];
    if (state.advCaseIdx >= list.length) state.advCaseIdx = 0;
    const isZh = state.lang === 'zh';

    const grid = document.getElementById('adv-case-grid');
    if (grid) {
      grid.className = 'case-grid ' + (list.length === 2 ? 'case-grid--2' : '');
      grid.innerHTML = list.map((c, idx) => `
        <button type="button" class="case-btn ${idx === state.advCaseIdx ? 'is-active' : ''}" data-adv-idx="${idx}">
          <span class="case-btn__title">${isZh ? c.title_zh : c.title_en}</span>
        </button>
      `).join('');
      grid.querySelectorAll('[data-adv-idx]').forEach(btn => {
        btn.addEventListener('click', () => { state.advCaseIdx = Number(btn.dataset.advIdx); renderAdvCases(); });
      });
    }

    const singleWrap = document.getElementById('adv-single-stage');
    const allWrap = document.getElementById('adv-all-stack');
    if (!singleWrap || !allWrap) return;

    if (state.advViewAll) {
      if (grid) grid.style.display = 'none';
      singleWrap.style.display = 'none';
      allWrap.style.display = 'grid';
      allWrap.innerHTML = list.map(c => `
        <div class="video-stage">
          <div class="video-stage__header"><h4 class="video-stage__title">${isZh ? c.title_zh : c.title_en}</h4></div>
          <div class="video-wrap video-wrap--light"><video class="video-strip-aspect" controls loop muted playsinline preload="metadata" src="${c.src}"></video></div>
        </div>
      `).join('');
    } else {
      if (grid) grid.style.display = 'grid';
      allWrap.style.display = 'none';
      singleWrap.style.display = 'block';
      const cur = list[state.advCaseIdx];
      document.getElementById('adv-stage-title').textContent = isZh ? cur.title_zh : cur.title_en;
      const vid = document.getElementById('adv-main-video');
      if (vid && vid.getAttribute('src') !== cur.src) {
        const wasPlaying = !vid.paused;
        vid.setAttribute('src', cur.src);
        vid.load();
        if (wasPlaying) vid.play().catch(() => {});
      }
    }
  }

  let advSync = null;
  let clAdvSync = null;
  function renderClAdvCases() {
    const isZh = state.lang === 'zh';
    const grid = document.getElementById('cl-adv-grid');
    if (grid) {
      grid.innerHTML = ADV_CL_CASES.map((c, idx) => `
        <button type="button" class="case-btn ${idx === state.clAdvIdx ? 'is-active' : ''}" data-cl-idx="${idx}">
          <span class="case-btn__title">${isZh ? c.title_zh : c.title_en}</span>
        </button>
      `).join('');
      grid.querySelectorAll('[data-cl-idx]').forEach(btn => {
        btn.addEventListener('click', () => { state.clAdvIdx = Number(btn.dataset.clIdx); renderClAdvCases(); });
      });
    }
    const cur = ADV_CL_CASES[state.clAdvIdx];
    const title = document.getElementById('cl-adv-title');
    const vid = document.getElementById('cl-adv-video');
    if (title) title.textContent = isZh ? cur.title_zh : cur.title_en;
    if (vid && vid.getAttribute('src') !== cur.src) {
      const wasPlaying = !vid.paused;
      vid.setAttribute('src', cur.src);
      vid.load();
      if (clAdvSync) clAdvSync.applyRate(vid);
      if (wasPlaying) vid.play().catch(() => {});
    }
    if (clAdvSync) { clAdvSync.bindVideoEvents(vid); clAdvSync.refreshUI(); }
  }

  let policySync = null;
  function renderPolicyStudio() {
    const rows = CLOSED_LOOP_TABLE[state.renderer].rows;
    if (!rows.some(r => r.id === state.policyId)) state.policyId = rows[0].id;
    const active = rows.find(r => r.id === state.policyId);

    document.querySelectorAll('[data-renderer-btn]').forEach(btn => {
      btn.classList.toggle('is-active', btn.dataset.rendererBtn === state.renderer);
    });

    const pillsEl = document.getElementById('policy-pills');
    if (pillsEl) {
      pillsEl.innerHTML = rows.map(r => `
        <button type="button" class="policy-pill ${r.id === state.policyId ? 'is-active' : ''}" data-policy-id="${r.id}">${r.policy}</button>
      `).join('');
      pillsEl.querySelectorAll('[data-policy-id]').forEach(btn => {
        btn.addEventListener('click', () => { state.policyId = btn.dataset.policyId; renderPolicyStudio(); });
      });
    }

    const rName = state.renderer === 'nurec' ? 'NuRec 3DGS' : 'OmniDreams';
    const titleA = document.getElementById('pol-vid-a-title');
    const metaA = document.getElementById('pol-vid-a-meta');
    if (titleA) titleA.textContent = `${rName} × ${active.policy}`;
    if (metaA) metaA.innerHTML = `${active.fam} · PDMS⋆ <strong>${active.pdms[0].toFixed(1)} → ${active.pdms[1].toFixed(1)} → ${active.pdms[2].toFixed(1)}%</strong> (↓ ${active.drop.toFixed(1)}%)`;

    const vidA = document.getElementById('pol-vid-a');
    if (vidA && vidA.getAttribute('src') !== active.video) {
      const wasPlaying = !vidA.paused;
      vidA.setAttribute('src', active.video);
      vidA.load();
      if (policySync) policySync.applyRate(vidA);
      if (wasPlaying) vidA.play().catch(() => {});
    }

    const cmpCard = document.getElementById('pol-card-b');
    const cmpControls = document.getElementById('compare-controls');
    const cmpBtn = document.getElementById('compare-toggle-btn');
    if (cmpBtn) cmpBtn.classList.toggle('is-primary', state.compareMode);

    if (cmpCard && cmpControls) {
      cmpCard.style.display = state.compareMode ? 'block' : 'none';
      cmpControls.style.display = state.compareMode ? 'flex' : 'none';
      if (state.compareMode) {
        const cmpRows = CLOSED_LOOP_TABLE[state.compareRenderer].rows;
        if (!cmpRows.some(r => r.id === state.comparePolicyId)) state.comparePolicyId = cmpRows[0].id;
        const selR = document.getElementById('cmp-renderer-sel');
        const selP = document.getElementById('cmp-policy-sel');
        if (selR) selR.value = state.compareRenderer;
        if (selP) selP.innerHTML = cmpRows.map(r => `<option value="${r.id}" ${r.id === state.comparePolicyId ? 'selected' : ''}>${r.policy}</option>`).join('');
        const activeB = cmpRows.find(r => r.id === state.comparePolicyId);
        const rNameB = state.compareRenderer === 'nurec' ? 'NuRec 3DGS' : 'OmniDreams';
        document.getElementById('pol-vid-b-title').textContent = `${rNameB} × ${activeB.policy}`;
        document.getElementById('pol-vid-b-meta').innerHTML = `PDMS⋆ <strong>${activeB.pdms[2].toFixed(1)}%</strong> (↓ ${activeB.drop.toFixed(1)}%)`;
        const vidB = document.getElementById('pol-vid-b');
        if (vidB && vidB.getAttribute('src') !== activeB.video) {
          vidB.setAttribute('src', activeB.video);
          vidB.load();
          if (policySync) policySync.applyRate(vidB);
        }
        if (policySync) policySync.bindVideoEvents(vidB);
      } else {
        const vidB = document.getElementById('pol-vid-b');
        if (vidB) vidB.pause();
      }
    }
    if (policySync) { policySync.bindVideoEvents(vidA); policySync.refreshUI(); }
  }

  function initNaturalisticGallery() {
    const cards = [...document.querySelectorAll('.nat-card')];
    const videos = cards.map(c => c.querySelector('video')).filter(Boolean);
    const playAllBtn = document.getElementById('nat-play-all');

    document.querySelectorAll('[data-nat-filter]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.natFilter = btn.dataset.natFilter;
        document.querySelectorAll('[data-nat-filter]').forEach(b => b.classList.toggle('is-active', b === btn));
        cards.forEach(card => {
          const match = state.natFilter === 'all' || card.dataset.cat === state.natFilter;
          card.classList.toggle('is-hidden', !match);
          if (!match) { const v = card.querySelector('video'); if (v) v.pause(); }
        });
      });
    });

    if (playAllBtn) {
      playAllBtn.addEventListener('click', () => {
        const visibleVids = cards.filter(c => !c.classList.contains('is-hidden')).map(c => c.querySelector('video')).filter(Boolean);
        state.natAllPlaying = !state.natAllPlaying;
        if (state.natAllPlaying) visibleVids.forEach(v => { v.muted = true; v.play().catch(() => {}); });
        else videos.forEach(v => v.pause());
        setPlayButtonState(playAllBtn, state.natAllPlaying, state.natAllPlaying ? I18N[state.lang].pause_all : I18N[state.lang].play_all);
        playAllBtn.classList.toggle('is-primary', state.natAllPlaying);
      });
    }
  }

  function initLightbox() {
    const lb = document.getElementById('lightbox');
    const lbMedia = document.getElementById('lightbox-media');
    const lbTitle = document.getElementById('lightbox-title');
    const lbClose = document.getElementById('lightbox-close');
    if (!lb) return;

    function openLightbox(src, title) {
      lbTitle.textContent = title || 'Figure Preview';
      lbMedia.innerHTML = `<img src="${src}" alt="${title || ''}" />`;
      lb.classList.add('is-open');
      lb.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }
    function closeLightbox() {
      lb.classList.remove('is-open');
      lb.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }
    document.querySelectorAll('[data-lightbox-src]').forEach(el => {
      el.addEventListener('click', () => openLightbox(el.dataset.lightboxSrc, el.dataset.lightboxTitle));
    });
    if (lbClose) lbClose.addEventListener('click', closeLightbox);
    lb.addEventListener('click', e => { if (e.target === lb) closeLightbox(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && lb.classList.contains('is-open')) closeLightbox(); });
  }

  function initScrollBehaviors() {
    const navbar = document.getElementById('navbar');
    const hero = document.getElementById('top');
    const progBar = document.getElementById('scroll-progress-bar');
    const fabTop = document.getElementById('fab-top');
    const navLinks = [...document.querySelectorAll('.navbar__links .nav-link[href^="#"]')];
    const sections = navLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);

    function onScroll() {
      const y = window.scrollY;
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      if (progBar) progBar.style.width = (docH > 0 ? Math.min(100, Math.max(0, (y / docH) * 100)) : 0) + '%';
      if (fabTop) fabTop.classList.toggle('is-visible', y > 480);

      if (navbar && hero) {
        const over = y < hero.offsetHeight - 80;
        if (over !== navbar.classList.contains('navbar--over-hero')) {
          navbar.classList.toggle('navbar--over-hero', over);
          syncLogos(false);
        }
      }

      let activeId = '';
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= 130) activeId = '#' + sec.id;
      }
      navLinks.forEach(a => a.classList.toggle('is-active', a.getAttribute('href') === activeId));
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    if (fabTop) fabTop.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));

    const menuBtn = document.getElementById('nav-menu-btn');
    const drawer = document.getElementById('mobile-drawer');
    if (menuBtn && drawer) {
      menuBtn.addEventListener('click', () => drawer.classList.toggle('is-open'));
      drawer.querySelectorAll('a').forEach(a => a.addEventListener('click', () => drawer.classList.remove('is-open')));
    }
  }

  function initVisitorCounter() {
    const uvEl = document.getElementById('busuanzi_value_site_uv');
    const pvEl = document.getElementById('busuanzi_value_site_pv');
    if (!uvEl || !pvEl) return;

    const formatNumeric = el => {
      const raw = (el.textContent || '').trim();
      if (/^\d{4,}$/.test(raw)) el.textContent = Number(raw).toLocaleString();
    };

    const isLocal = location.protocol === 'file:' ||
      location.hostname === 'localhost' ||
      location.hostname === '127.0.0.1' ||
      location.hostname === '[::1]';

    if (isLocal) {
      try {
        const pv = (parseInt(localStorage.getItem('vast-local-pv') || '0', 10) || 0) + 1;
        localStorage.setItem('vast-local-pv', String(pv));
        let uv = parseInt(localStorage.getItem('vast-local-uv') || '0', 10) || 0;
        if (!uv) {
          uv = 1;
          localStorage.setItem('vast-local-uv', '1');
        }
        uvEl.textContent = uv.toLocaleString();
        pvEl.textContent = pv.toLocaleString();
      } catch {
        uvEl.textContent = '1';
        pvEl.textContent = '1';
      }
      return;
    }

    const hasValue = () => /\d/.test(uvEl.textContent || '') || /\d/.test(pvEl.textContent || '');
    const hasBothValues = () => /\d/.test(uvEl.textContent || '') && /\d/.test(pvEl.textContent || '');
    const providers = [
      'https://events.vercount.one/js',
      'https://cn.vercount.one/js',
      'https://busuanzi.ibruce.info/busuanzi/2.3/busuanzi.pure.mini.js',
    ];

    let idx = 0;
    let fallbackTimer = null;

    const observer = new MutationObserver(() => {
      if (hasValue()) {
        clearTimeout(fallbackTimer);
        formatNumeric(uvEl);
        formatNumeric(pvEl);
      }
      if (hasBothValues()) {
        observer.disconnect();
      }
    });
    observer.observe(uvEl, { childList: true, characterData: true, subtree: true });
    observer.observe(pvEl, { childList: true, characterData: true, subtree: true });

    function loadNext() {
      if (hasValue() || idx >= providers.length) return;
      const src = providers[idx++];
      const script = document.createElement('script');
      script.async = true;
      script.src = src;
      script.onerror = () => {
        clearTimeout(fallbackTimer);
        loadNext();
      };
      document.head.appendChild(script);
      clearTimeout(fallbackTimer);
      fallbackTimer = setTimeout(() => {
        if (!hasValue()) loadNext();
      }, 4500);
    }

    loadNext();
  }

  document.addEventListener('DOMContentLoaded', () => {
    onEl('theme-toggle', 'click', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark'));
    onEl('lang-toggle', 'click', () => applyLanguage(state.lang === 'en' ? 'zh' : 'en'));
    document.querySelectorAll('[data-logo-style]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.logoStyle = btn.dataset.logoStyle;
        localStorage.setItem('vast_logo_style', state.logoStyle);
        syncLogos(true);
      });
    });
    onEl('replay-hero-logo', 'click', () => syncLogos(true));

    document.querySelectorAll('[data-bench-tab]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.benchTab = btn.dataset.benchTab;
        state.benchSort = { key: null, dir: null };
        document.querySelectorAll('[data-bench-tab]').forEach(b => b.classList.toggle('is-active', b === btn));
        renderBenchmarkTable();
      });
    });
    onEl('bench-search', 'input', e => { state.benchSearch = e.target.value; renderBenchmarkTable(); });
    onEl('bench-reset', 'click', () => {
      state.benchSearch = ''; state.benchSort = { key: null, dir: null };
      const inp = document.getElementById('bench-search'); if (inp) inp.value = '';
      renderBenchmarkTable();
    });

    document.querySelectorAll('[data-adv-cat]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.advCategory = btn.dataset.advCat; state.advCaseIdx = 0;
        document.querySelectorAll('[data-adv-cat]').forEach(b => b.classList.toggle('is-active', b === btn));
        renderAdvCases();
      });
    });
    onEl('adv-view-all-btn', 'click', () => {
      state.advViewAll = !state.advViewAll;
      const btn = document.getElementById('adv-view-all-btn');
      btn.textContent = state.advViewAll ? I18N[state.lang].view_single_btn : I18N[state.lang].view_all_btn;
      btn.classList.toggle('is-primary', state.advViewAll);
      renderAdvCases();
    });

    advSync = attachSyncBar({
      playBtnId: 'adv-play-btn', sliderId: 'adv-slider', timeId: 'adv-time', speedGroup: 'adv',
      getVideos: () => [document.getElementById('adv-main-video')],
    });
    advSync.bindVideoEvents(document.getElementById('adv-main-video'));

    clAdvSync = attachSyncBar({
      playBtnId: 'cl-adv-play-btn', sliderId: 'cl-adv-slider', timeId: 'cl-adv-time', speedGroup: 'cladv',
      getVideos: () => [document.getElementById('cl-adv-video')],
    });

    policySync = attachSyncBar({
      playBtnId: 'pol-play-btn', sliderId: 'pol-slider', timeId: 'pol-time', speedGroup: 'pol',
      getVideos: () => state.compareMode ? [document.getElementById('pol-vid-a'), document.getElementById('pol-vid-b')] : [document.getElementById('pol-vid-a')],
    });

    document.querySelectorAll('[data-renderer-btn]').forEach(btn => {
      btn.addEventListener('click', () => { state.renderer = btn.dataset.rendererBtn; renderPolicyStudio(); });
    });
    onEl('compare-toggle-btn', 'click', () => { state.compareMode = !state.compareMode; renderPolicyStudio(); });
    onEl('cmp-renderer-sel', 'change', e => { state.compareRenderer = e.target.value; renderPolicyStudio(); });
    onEl('cmp-policy-sel', 'change', e => { state.comparePolicyId = e.target.value; renderPolicyStudio(); });

    initNaturalisticGallery();
    initLightbox();
    initScrollBehaviors();
    initVisitorCounter();
    applyTheme(state.theme);
    applyLanguage(state.lang);
  });
})();
