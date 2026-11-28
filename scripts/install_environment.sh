#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="${1:-${project_dir}/.venv}"
python_cmd="${PYTHON:-python3.11}"
"${python_cmd}" -c 'import sys; assert sys.version_info[:2] == (3,11), "Use Python 3.11"'
if ! command -v nvcc >/dev/null 2>&1; then
  echo 'CUDA toolkit with nvcc is required to install Mamba/causal-conv1d. Load CUDA 12.1 first.' >&2
  exit 1
fi
"${python_cmd}" -m venv "${venv_dir}"
venv_python="${venv_dir}/bin/python"
export MAX_JOBS="${MAX_JOBS:-4}"
"${venv_python}" -m pip install --upgrade pip setuptools wheel packaging ninja
"${venv_python}" -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
"${venv_python}" -m pip install --only-binary=:all: torch-scatter==2.1.2 torch-cluster==1.6.3 \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
"${venv_python}" -m pip install -r "${project_dir}/requirements.txt"
# Only Waymo's Scenario/submission protobufs and submission_specs are used.
# Install the SDK without its unrelated official evaluator/JAX dependencies;
# the TensorFlow CPU and protobuf versions used here are pinned above.
"${venv_python}" -m pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.4
"${venv_python}" -m pip install --no-build-isolation causal-conv1d==1.5.3.post1
"${venv_python}" -m pip install --no-build-isolation mamba-ssm==2.2.6.post3
"${venv_python}" "${project_dir}/scripts/check_environment.py"
echo "Environment ready. Activate with: source ${venv_dir}/bin/activate"
