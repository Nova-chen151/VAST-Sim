[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Qwen3-VL-8B-Instruct (`checkpoints/shared/Qwen3-VL-8B/`)

Shared vision-language model required by `--ego drivewam` for navigation/scene prompting.

## Model to Download

- **Hugging Face**: [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) *(Apache-2.0)*
- **Pinned Revision**: `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- **Approx. Size**: ~17.55 GB (4 safetensors shards + index, config, tokenizer, preprocessor)

## Expected Directory Layout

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

## Download Command

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir checkpoints/shared/Qwen3-VL-8B
```

Also create the compatibility symlink `checkpoints/weights/qwen3_vl_8b -> ../shared/Qwen3-VL-8B` (see [`checkpoints/weights/README.md`](../../weights/README.md)).
