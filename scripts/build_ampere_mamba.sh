#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source_archive=${1:?Path to official mamba-v2.2.6.post3.tar.gz}
build=${2:?New build directory}
: "${CUDA_HOME:?Set CUDA_HOME to a PyTorch-compatible CUDA toolkit (12.1 for supplied runtime)}"
expected=a15cb544d6e64e8c1097cef57c0a77b0c7dc464bf8326d85f9928c393ad77e00
actual=$(sha256sum "$source_archive" | cut -d ' ' -f 1)
[ "$actual" = "$expected" ] || { echo 'Mamba source checksum mismatch' >&2; exit 2; }
export VAST_MAMBA_SOURCE_ARCHIVE=$(realpath "$source_archive")
mkdir "$build"
tar -xzf "$source_archive" -C "$build" --strip-components=1
export PYTHONHOME="$root/runtime/vast_python" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$PYTHONHOME/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$PYTHONHOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=${MAX_JOBS:-2} MAMBA_FORCE_BUILD=TRUE
export CC=${CC:-gcc} CXX=${CXX:-g++}
compiler_major=$($CXX -dumpversion | cut -d . -f 1)
[ "$compiler_major" -ge 9 ] || { echo 'PyTorch 2.4 requires GCC 9 or newer; set CC and CXX.' >&2; exit 2; }
python_headers=${VAST_PYTHON_INCLUDE:-$PYTHONHOME/include/python3.11}
[ -f "$python_headers/Python.h" ] && [ -f "$python_headers/pyconfig.h" ] || { echo 'Python 3.11 development headers missing; set VAST_PYTHON_INCLUDE.' >&2; exit 2; }
export CPLUS_INCLUDE_PATH="$python_headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
unset PYTHONPATH
cd "$build"
"$PYTHONHOME/bin/python3.11" - <<'PY'
from pathlib import Path
p=Path('setup.py');s=p.read_text();p.with_name('setup.py.original').write_text(s)
a=s.index('        if bare_metal_version <= Version("12.9"):')
b=s.index('\n\n    # HACK:',a)
s=s[:a]+'        cc_flag = ["-gencode", "arch=compute_80,code=sm_80"]\n'+s[b:]
s=s.replace('return nvcc_extra_args + ["--threads", "4"]','return nvcc_extra_args + ["--threads", "2"]')
p.write_text(s)
PY
"$PYTHONHOME/bin/python3.11" - "$build/extension" <<'PYBUILD'
import os,runpy,sys,sysconfig
# A relocated Conda interpreter may retain the source machine's compiler flags.
# Override only this build process; the imported Python installation stays immutable.
cfg=sysconfig.get_config_vars()
cfg.update(CC=os.environ['CC'],CXX=os.environ['CXX'],CFLAGS='-O2 -fPIC',
           PY_CFLAGS='-O2 -fPIC',CCSHARED='-fPIC',LDFLAGS='',
           LDSHARED=os.environ['CXX']+' -shared',BLDSHARED=os.environ['CXX']+' -shared')
sys.argv=['setup.py','build_ext','--build-lib',sys.argv[1]]
runpy.run_path('setup.py',run_name='__main__')
PYBUILD
"$PYTHONHOME/bin/python3.11" - <<'PY'
from pathlib import Path
import hashlib,json,platform,subprocess,torch,os
r=Path.cwd();so=next((r/'extension').glob('selective_scan_cuda*.so'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(r/'extension/build_receipt.json').write_text(json.dumps({'source_tag':'v2.2.6.post3','source_sha256':sha(Path(os.environ['VAST_MAMBA_SOURCE_ARCHIVE'])),'setup_original_sha256':sha(r/'setup.py.original'),'setup_patched_sha256':sha(r/'setup.py'),'changes':'CUDA architecture sm_80, compiler thread count and process-local relocated-interpreter compiler flags; kernels unchanged','torch':torch.__version__,'cuda':torch.version.cuda,'cxx11abi':torch._C._GLIBCXX_USE_CXX11_ABI,'glibc':platform.libc_ver(),'compiler':subprocess.check_output([os.environ['CXX'],'--version'],text=True).splitlines()[0],'extension':so.name,'extension_sha256':sha(so)},indent=2)+'\n')
print('MAMBA_SM80_BUILD_OK',flush=True)
PY
