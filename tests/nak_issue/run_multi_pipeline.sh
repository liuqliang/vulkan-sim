#!/usr/bin/env bash
# Build and run the two-pipeline strict NAK experiment in a new directory.
set -euo pipefail
unset NVK_TEST_CASE
tests=$(cd "$(dirname "$0")" && pwd)
sim=$(cd "$tests/../.." && pwd)
out=$(realpath -m "${1:?usage: run_multi_pipeline.sh NEW_OUTPUT_DIRECTORY}")
mkdir "$out"
mkdir "$out/mesa"
icd=${RAYTRACER_SIM_ICD:-$sim/build/nvk-sim-icd/nvk_sim.json}
support=$(dirname "$icd")/compiler-support/src
ln -s "$(realpath "$support")" "$out/mesa/src"
cd "$out"
cc -std=c11 -Wall -Wextra -Werror "$tests/nvk_multi_pipeline.c" -o experiment -lvulkan
glslangValidator --target-env vulkan1.2 -V "$tests/multi_pipeline.rgen" -o a.spv
glslangValidator --target-env vulkan1.2 -V -DPIPELINE_B=1 "$tests/multi_pipeline.rgen" -o b.spv
glslangValidator --target-env vulkan1.2 -V "$tests/multi_pipeline.rmiss" -o miss.spv
glslangValidator --target-env vulkan1.2 -V "$tests/multi_pipeline.rchit" -o hit.spv
cp "$sim"/configs/tested-cfgs/SM75_RTX2060/{gpgpusim.config,config_turing_islip.icnt} .
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" GPGPUSIM_ROOT="$sim" MESA_ROOT="$out/mesa/"
export SIM_PROFILE=${SIM_PROFILE:-optimized}
eval "$(python3 "$sim/../../run_sh/simulator_profile.py")"
export VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" NOUVEAU_CHIPSET=162
export VULKAN_SIM_NAK_MODE=timing VULKAN_SIM_RT_FRONTEND=nvk PTX_SIM_MODE_FUNC=0
export VULKAN_SIM_NAK_TRACE=1 VULKAN_SIM_NAK_TRACE_FILE="$out/issue" VULKAN_SIM_STORAGE_IMAGE_AUDIT=1
export VULKAN_SIM_RT_EVENT_TRACE="$out/events"
ulimit -c 0
LD_PRELOAD="${VULKAN_SIM_NVK_SHIM:-$sim/build/nak-sm75/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so}" \
    taskset -c "${SIM_CPU_LIST:-0-7}" ./experiment >render.log 2>&1
python3 -B "$tests/verify_multi_pipeline.py" "$out" >summary.json
