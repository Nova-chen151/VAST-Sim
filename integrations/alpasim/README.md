[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# VAST-Sim AlpaSim Integration

This directory contains the AlpaSim v0.134.0 traffic prior adapter, Slurm launcher (`tools/vast.py`), manifest template, and BEV/camera media export utilities invoked by the root entry point `run_alpasim.py`.

For full setup instructions, checkpoint downloads, GPU allocation defaults, and troubleshooting, see:
- [`docs/alpasim.md`](../../docs/alpasim.md) — Closed-loop evaluation guide
- [`docs/install.md`](../../docs/install.md) — Environment and Ampere (`sm_80`) CUDA overlay installation
- [`checkpoints/README.md`](../../checkpoints/README.md) — Required model weights and symlink layout
- [`runtime/README.md`](../../runtime/README.md) — Required Singularity containers and Python environments

## Quick Reference

```bash
# Run from repository root
python run_alpasim.py list
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only

python run_alpasim.py run --renderer nurec --ego alpamayo-r1 \
  --out outputs/alpasim/nurec_r1 --smoke --account YOUR_ACCOUNT

python run_alpasim.py run --renderer omnidreams --ego alpamayo-r1 \
  --out outputs/alpasim/omni_r1 --smoke --account YOUR_ACCOUNT

python run_alpasim.py export --run outputs/alpasim/nurec_r1
```

## Optional Offline Bundle Import

If migrating from an existing offline AlpaSim asset bundle:

```bash
python scripts/import_alpasim_bundle.py --source /path/to/offline_bundle --mode copy
python scripts/verify_drivewam_bundle.py
```

Use `--mode hardlink` only on a single shared filesystem with immutable source weights.
