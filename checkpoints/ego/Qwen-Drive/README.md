[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Qwen-Drive Checkpoint (`checkpoints/ego/Qwen-Drive/`)

Required for `--ego qwen-drive-sft` and `--ego qwen-drive-rl` with the `nurec` renderer.

## Model to Download

- **Hugging Face**: [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) *(Apache-2.0)*
- **ModelScope** (mirror): [`Qwen/Qwen-Drive-1.0-4B`](https://modelscope.cn/models/Qwen/Qwen-Drive-1.0-4B)
- **Pinned Revision**: `28484089a7cc8c335cf5089fb0745cf7c49b6eaa`
- **Approx. Size**: ~13.76 GB

## Expected Directory Layout

```text
checkpoints/ego/Qwen-Drive/
├── config.json
├── generation_config.json
├── model.safetensors               # shared VLM backbone (~9.08 GB)
├── preprocessor_config.json
├── tokenizer.json / vocab.json / merges.txt / chat_template.*
├── perception/
│   ├── config.json
│   └── model.safetensors           # (~500 MB)
├── planner-sft/
│   ├── config.json
│   └── model.safetensors           # (~2.08 GB, used by qwen-drive-sft)
└── planner-rl/
    ├── config.json
    └── model.safetensors           # (~2.08 GB, used by qwen-drive-rl)
```

## Download Command

```bash
huggingface-cli download Qwen/Qwen-Drive-1.0-4B \
  --revision 28484089a7cc8c335cf5089fb0745cf7c49b6eaa \
  --local-dir checkpoints/ego/Qwen-Drive
```

## Additional Requirements

Create the compatibility symlink `checkpoints/weights/qwen_drive -> ../ego/Qwen-Drive` as described in [`checkpoints/weights/README.md`](../../weights/README.md).
