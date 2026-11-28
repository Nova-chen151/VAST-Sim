# AlpaSim 3D Closed-Loop Evaluation Guide

VAST-Sim integrates with [AlpaSim](https://github.com/NVlabs/alpasim) (v0.134.0) to drive reactive multi-agent surrounding traffic while evaluating end-to-end ego driving policies under **NuRec** (neural 3D reconstruction) or **OmniDreams** (30 FPS single-view distilled video world model).

Run all commands from the VAST-Sim repository root.

---

## 1. Prerequisites

1. **System**: Linux x86_64, Slurm, NVIDIA GPUs, Singularity or Apptainer, `unsquashfs`, and user/network namespaces. OmniDreams requires an NVIDIA host driver `>= 580`.
2. **Checkpoints**: Populate `checkpoints/vast_sim/womd/best_ema.ckpt`, the target renderer (`checkpoints/renderers/nurec/` or `checkpoints/renderers/omnidreams/`), the chosen ego policy under `checkpoints/ego/`, any shared dependencies under `checkpoints/shared/`, and symlinks under `checkpoints/weights/` and `checkpoints/shared/hub_views/`. See [`checkpoints/README.md`](../checkpoints/README.md).
3. **Runtime Containers**: Populate [`runtime/`](../runtime/README.md) (`alpasim-base-0.134.0.sif`, `nre-ga-26.04.sif`, `flashdreams.sif`, `runtime/vast_python/`, and `runtime/ego_deps/`).
4. **Scene Metadata**: Prepared metadata and BEV map for the bundled example scene (`31e55046-8717-4b57-bd9b-5dd01edf8f97`) are included under `assets/scenes/`.

Verify all required files for a profile before submitting a job:

```bash
python run_alpasim.py list
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only
```

---

## 2. Supported Profiles & Default GPU Allocations

| `--ego` | NuRec | OmniDreams | Default Allocation |
|---|:---:|:---:|---|
| `alpamayo-r1` | ✓ | ✓ | NuRec: 1 × L40 / OmniDreams: 2 × L40 |
| `alpamayo-1.5` | ✓ | ✓ | NuRec: 1 × L40 / OmniDreams: 2 × L40 |
| `alpamayo2` | ✓ | ✓ | 2 × A800 (both renderers) |
| `qwen-drive-sft` | ✓ | — | 1 × L40 |
| `qwen-drive-rl` | ✓ | — | 1 × L40 |
| `drivewam` | ✓ | ✓ | NuRec: 2 × L40 / OmniDreams: 2 × A800 |
| `simwam` | ✓ | ✓ | NuRec: 1 × L40 / OmniDreams: 2 × L40 |
| `transfuser` | ✓ | — | 1 × L40 |
| `vavam` | ✓ | ✓ | NuRec: 1 × L40 / OmniDreams: 2 × L40 |

Override cluster placement via `--partition`, `--gpu-type`, `--account`, `--qos`, `--nodelist`, or `--exclude`.

---

## 3. Running Simulations

Always specify a **new** `--out` directory for each run (existing directories are rejected to protect prior logs):

```bash
# Short smoke test (~1.2-1.3 s of closed-loop execution after warm-up; skips video export)
python run_alpasim.py run \
  --renderer nurec --ego alpamayo-r1 \
  --out outputs/alpasim/nurec_r1_smoke --smoke --account YOUR_ACCOUNT

# Full closed-loop rollout with automatic camera & BEV video export
python run_alpasim.py run \
  --renderer omnidreams --ego alpamayo-r1 \
  --out outputs/alpasim/omni_r1_full --account YOUR_ACCOUNT
```

Useful flags:
- `--allocated`: Execute synchronously inside an already allocated Slurm job.
- `--prepare-only`: Render the run manifest and `offline.env` without submitting a Slurm job.
- `--container /path/to/singularity`: Override container executable if not on `PATH`.
- `--nodelist`: Target nodes with driver `>= 580` for OmniDreams.

Re-export BEV and camera videos from a completed rollout without re-running simulation:

```bash
python run_alpasim.py export --run outputs/alpasim/omni_r1_full
```

---

## 4. Renderer Timing Contracts

- **VAST-Sim Traffic Prior**: Runs at a 10 Hz causal history grid with the same materialized epoch-31 EMA (`noise_scale=0.85`, 8-step Heun solver, 5-step execution commitment).
- **NuRec**: 3.0 s replay warm-up, 10 Hz (`100,000 μs`) execution clock.
- **OmniDreams**: 3.099969 s replay warm-up, 30 FPS video rendering, and `266,664 μs` control step.

---

## 5. Troubleshooting

| Issue | Resolution |
|---|---|
| Missing `best_ema.ckpt`, `.sif`, or `.usdz` | Download required assets following [`checkpoints/README.md`](../checkpoints/README.md) and [`runtime/README.md`](../runtime/README.md). |
| `no kernel image is available` on A800 | Install the isolated `sm_80` CUDA overlay under `runtime/vast_cuda80/` (see [`docs/install.md`](./install.md)). |
| Offline Hugging Face processor lookup failure | Verify relative symlinks in `checkpoints/shared/hub_views/` and `checkpoints/shared/alpasim_hf_cache/`. |
| OmniDreams pauses ~10 min on first frame | Expected on a cold cache while CUDA kernels compile; monitor `<out>/renderer.log` for progress. |
| Profile SHA256 mismatch | Pinned YAML configs under `configs/alpasim/<renderer>/<ego>/` are verified against `profile.json`. |
