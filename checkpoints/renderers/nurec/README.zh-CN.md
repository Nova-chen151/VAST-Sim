[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# NuRec 场景 USDZ（`checkpoints/renderers/nurec/`）

供 `--renderer nurec` 使用（`--renderer omnidreams` 也会读取该场景几何文件）。

## 需要下载的资产

- **Hugging Face 数据集**：[`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) *（受限数据集，请先同意 NVIDIA AV Dataset License）*
- **示例场景 UUID**：`31e55046-8717-4b57-bd9b-5dd01edf8f97`
- **约占空间**：约 1.93 GB（`1,933,638,978` 字节）

## 目标目录结构

```text
checkpoints/renderers/nurec/
└── 31e55046-8717-4b57-bd9b-5dd01edf8f97/
    └── 31e55046-8717-4b57-bd9b-5dd01edf8f97.usdz
```

## 下载命令

```bash
huggingface-cli download nvidia/PhysicalAI-Autonomous-Vehicles-NuRec \
  --repo-type dataset \
  --include "*31e55046-8717-4b57-bd9b-5dd01edf8f97*" \
  --local-dir /tmp/nurec_download

mkdir -p checkpoints/renderers/nurec/31e55046-8717-4b57-bd9b-5dd01edf8f97
mv /tmp/nurec_download/**/31e55046-8717-4b57-bd9b-5dd01edf8f97.usdz \
   checkpoints/renderers/nurec/31e55046-8717-4b57-bd9b-5dd01edf8f97/
```

配套的预提取场景元数据与 BEV 底图已随仓库保存在 `assets/scenes/`。
