# Installation Guide

## 1. System Requirements

### Standalone VAST-Sim (WOMD Traffic Simulation)
- **OS**: Linux x86_64
- **Python**: 3.11
- **GPU**: NVIDIA CUDA GPU (validated on Ada `sm_89` / L40 and Ampere `sm_80` / A800)
- **CUDA / Compiler**: CUDA Toolkit 12.1 (`nvcc`) and a compatible C++ compiler (GCC ≥ 9; e.g., GCC 10.5) for compiling `causal-conv1d` and `mamba-ssm`.

### 3D Closed-Loop Evaluation (AlpaSim + NuRec / OmniDreams)
- Slurm, NVIDIA GPU driver (`>= 580` required for OmniDreams), Singularity or Apptainer, `unsquashfs`, and user/network namespaces.
- The top-level launcher (`run_alpasim.py`) uses only the Python ≥ 3.11 standard library.

---

## 2. Install VAST-Sim Python Environment

Load CUDA 12.1 and your C++ compiler module on your host/cluster, then clone the repository and run the setup script:

```bash
git clone https://github.com/Nova-chen151/VAST-Sim.git
cd VAST-Sim
bash scripts/install_environment.sh
source .venv/bin/activate
python scripts/check_environment.py
```

To install into a custom directory (for example `runtime/vast_python` for AlpaSim):

```bash
PYTHON=python3.11 bash scripts/install_environment.sh /path/to/vast-venv
source /path/to/vast-venv/bin/activate
```

Pinned core versions installed by `scripts/install_environment.sh` and `requirements.txt`:
- `torch==2.4.1+cu121`
- `torch-scatter==2.1.2`, `torch-cluster==1.6.3`, `torch-geometric==2.6.1`
- `causal-conv1d==1.5.3.post1`, `mamba-ssm==2.2.6.post3`
- `waymo-open-dataset-tf-2-12-0==1.6.4` (`--no-deps`), `tensorflow-cpu==2.12.0`, `protobuf==4.25.8`
- `lightning==2.4.0`, `pytorch-lightning==2.5.5`, `omegaconf==2.3.0`, `hydra-core==1.3.2`

---

## 3. Ampere (A800 / `sm_80`) CUDA Overlay

If your base environment (`runtime/vast_python`) contains Ada-only (`sm_89`, L40) PyG/Mamba binaries and you also schedule jobs on Ampere (`sm_80`, A800/A100) GPUs, install an isolated overlay under `runtime/vast_cuda80/` without modifying the base runtime.

1. Download the three pinned wheels listed in `scripts/install_ampere_overlay.py` from:
   - [PyG wheel index (torch 2.4.0 + cu121)](https://data.pyg.org/whl/torch-2.4.0+cu121.html)
   - [Mamba v2.2.6.post3 release](https://github.com/state-spaces/mamba/releases/tag/v2.2.6.post3)
2. Install the overlay inside a compute allocation:
   ```bash
   python scripts/install_ampere_overlay.py --wheels /path/to/downloaded/wheels
   ```
3. On hosts with GLIBC `< 2.32`, build `mamba-ssm==2.2.6.post3` from its official source tarball first:
   ```bash
   export CUDA_HOME=/path/to/cuda-12.1
   export CC=/path/to/gcc-10/bin/gcc
   export CXX=/path/to/gcc-10/bin/g++
   export VAST_PYTHON_INCLUDE=/path/to/python3.11/include/python3.11

   bash scripts/build_ampere_mamba.sh /path/to/mamba-v2.2.6.post3.tar.gz /path/to/mamba-build
   python scripts/install_ampere_overlay.py \
     --wheels /path/to/downloaded/wheels \
     --mamba-build /path/to/mamba-build/extension
   ```

`integrations/alpasim/tools/prior_python.sh` automatically selects `runtime/vast_cuda80` on `sm_80` GPUs. You can also explicitly override the overlay path via `VAST_PYTHON_OVERLAY`.

---

## 4. Verification

```bash
# Structural and contract tests (no GPU needed)
python3 -m unittest discover -s tests -v

# GPU + checkpoint verification
python scripts/check_environment.py \
  --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0
```
