[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Qwen-Drive 权重（`checkpoints/ego/Qwen-Drive/`）

供 `--ego qwen-drive-sft` 与 `--ego qwen-drive-rl` 在 `nurec` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) *（Apache-2.0）*
- **ModelScope（国内镜像）**：[`Qwen/Qwen-Drive-1.0-4B`](https://modelscope.cn/models/Qwen/Qwen-Drive-1.0-4B)
- **固定 Revision**：`28484089a7cc8c335cf5089fb0745cf7c49b6eaa`
- **约占空间**：约 13.76 GB

## 目标目录结构

```text
checkpoints/ego/Qwen-Drive/
├── config.json
├── generation_config.json
├── model.safetensors               # 共享 VLM 底座（约 9.08 GB）
├── preprocessor_config.json
├── tokenizer.json / vocab.json / merges.txt / chat_template.*
├── perception/
│   ├── config.json
│   └── model.safetensors           # （约 500 MB）
├── planner-sft/
│   ├── config.json
│   └── model.safetensors           # （约 2.08 GB，供 qwen-drive-sft 使用）
└── planner-rl/
    ├── config.json
    └── model.safetensors           # （约 2.08 GB，供 qwen-drive-rl 使用）
```

## 下载命令

```bash
huggingface-cli download Qwen/Qwen-Drive-1.0-4B \
  --revision 28484089a7cc8c335cf5089fb0745cf7c49b6eaa \
  --local-dir checkpoints/ego/Qwen-Drive
```

## 附加依赖

请按 [`checkpoints/weights/README.zh-CN.md`](../../weights/README.zh-CN.md) 创建兼容软链接 `checkpoints/weights/qwen_drive -> ../ego/Qwen-Drive`。
