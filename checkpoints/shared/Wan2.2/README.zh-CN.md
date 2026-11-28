[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Wan2.2-TI2V-5B VAE 与文本编码器（`checkpoints/shared/Wan2.2/`）

供 `--ego simwam` 使用的共享视频 VAE 与 UMT5-XXL 文本编码器/分词器。

## 需要下载的模型

- **Hugging Face**：[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) *（Apache-2.0）*
- **固定 Revision**：`921dbaf3f1674a56f47e83fb80a34bac8a8f203e`
- **约占空间**：约 14.20 GB（`Wan2.2_VAE.pth` + `models_t5_umt5-xxl-enc-bf16.pth` + `google/umt5-xxl/`）

## 目标目录结构

```text
checkpoints/shared/Wan2.2/
├── Wan2.2_VAE.pth                        # （约 2.82 GB）
├── models_t5_umt5-xxl-enc-bf16.pth       # （约 11.36 GB）
└── google/
    └── umt5-xxl/
        ├── special_tokens_map.json
        ├── spiece.model
        ├── tokenizer.json
        └── tokenizer_config.json
```

## 下载命令

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include "Wan2.2_VAE.pth" "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" \
  --local-dir checkpoints/shared/Wan2.2
```

同时请按 [`checkpoints/weights/README.zh-CN.md`](../../weights/README.zh-CN.md) 创建兼容软链接 `checkpoints/weights/wan22 -> ../shared/Wan2.2`。
