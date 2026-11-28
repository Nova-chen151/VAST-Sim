[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# TransFuser 权重（`checkpoints/ego/TransFuser/`）

供 `--ego transfuser` 在 `nurec` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) *（AlpaSim 适配的 Latent TransFuser v6 / LTFv6）*
- **约占空间**：约 249 MB

## 目标目录结构

```text
checkpoints/ego/TransFuser/
├── config.json         # （约 8 KB）
└── model_0060.pth      # （约 249 MB）
```

## 下载命令

```bash
huggingface-cli download longpollehn/tfv6_navsim \
  model_0060.pth config.json \
  --local-dir checkpoints/ego/TransFuser
```
