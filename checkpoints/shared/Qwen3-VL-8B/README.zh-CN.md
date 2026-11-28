[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Qwen3-VL-8B-Instruct（`checkpoints/shared/Qwen3-VL-8B/`）

供 `--ego drivewam` 用于导航与场景提示推理的共享视觉语言模型。

## 需要下载的模型

- **Hugging Face**：[`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) *（Apache-2.0）*
- **固定 Revision**：`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- **约占空间**：约 17.55 GB（4 个 safetensors 分片 + index、配置、分词器与预处理器）

## 目标目录结构

```text
checkpoints/shared/Qwen3-VL-8B/
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── video_preprocessor_config.json
├── tokenizer.json / vocab.json / merges.txt / chat_template.json
├── model.safetensors.index.json
└── model-0000{1..4}-of-00004.safetensors
```

## 下载命令

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir checkpoints/shared/Qwen3-VL-8B
```

同时请按 [`checkpoints/weights/README.zh-CN.md`](../../weights/README.zh-CN.md) 创建兼容软链接 `checkpoints/weights/qwen3_vl_8b -> ../shared/Qwen3-VL-8B`。
