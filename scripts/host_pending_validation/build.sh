#!/usr/bin/env bash
set -e
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
export CUDA_INSTALL_PATH=/usr/local/cuda-11.8
export CPATH="$(python3 - <<'PY'
from pathlib import Path
p=Path('/home/liuql/projects/graphics/mesa-vulkan-sim/build')
print(':'.join(['/home/liuql/projects/graphics/embree-3.13.4.x86_64.linux/include']+sorted({str(f.parent) for f in p.rglob('*.h')})))
PY
)"
source vulkan-sim/setup_environment release
make -C vulkan-sim -j12
