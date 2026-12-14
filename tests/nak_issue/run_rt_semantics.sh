#!/usr/bin/env bash
# Run a strict NAK functional probe and preserve the identical 5060 inputs.
set -euo pipefail
unset NVK_TEST_CASE
tests=$(cd "$(dirname "$0")" && pwd)
sim=$(cd "$tests/../.." && pwd)
out=$(realpath -m "${1:?usage: run_rt_semantics.sh NEW_OUTPUT_DIRECTORY}")
mkdir "$out"
mkdir "$out/mesa"
icd=${RAYTRACER_SIM_ICD:-$sim/build/nvk-sim-icd/nvk_sim.json}
scripts="$sim/../run_sh"
[[ -f "$scripts/simulator_profile.py" ]] || scripts="$sim/../../run_sh"
cd "$out"
mode=${2:-flags}
echo "$mode" > mode
defines=()
case "$mode" in
    flags) ;;
    identity) defines=(-DIDENTITY=1) ;;
    callfirst|calllast|empty|record|record-swap|record-short)
        defines=(-DCALLABLE=1)
        if [[ "$mode" == record* ]]; then defines+=(-DRECORD=1); fi
        glslangValidator --target-env vulkan1.2 -V "${defines[@]}" "$tests/semantics.rcall" -o call.spv ;;
    *) exit 2 ;;
esac
cc -std=c11 -Wall -Wextra -Werror "$tests/nvk_rt_semantics.c" -o experiment -lvulkan
for pair in "rgen ray" "rchit hit" "rahit any" "rmiss miss"; do
    read -r stage file <<< "$pair"
    glslangValidator --target-env vulkan1.2 -V "${defines[@]}" "$tests/semantics.$stage" -o "$file.spv"
done
cp "$sim"/configs/tested-cfgs/SM75_RTX2060/{gpgpusim.config,config_turing_islip.icnt} .
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" GPGPUSIM_ROOT="$sim" MESA_ROOT="$out/mesa/"
export SIM_PROFILE=${SIM_PROFILE:-optimized}
eval "$(python3 "$scripts/simulator_profile.py")"
export VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" NOUVEAU_CHIPSET=162
export VULKAN_SIM_NAK_MODE=timing VULKAN_SIM_RT_FRONTEND=nvk PTX_SIM_MODE_FUNC=0
export VULKAN_SIM_NAK_TRACE=1 VULKAN_SIM_NAK_TRACE_FILE="$out/issue" VULKAN_SIM_STORAGE_IMAGE_AUDIT=1
export VULKAN_SIM_RT_EVENT_TRACE="$out/events"
export VULKAN_SIM_NAK_DEPENDENCY_TRACE=1 VULKAN_SIM_TEST_ORDINARY_LSU_ORDER=1
ulimit -c 0
code=0
LD_PRELOAD="${VULKAN_SIM_NVK_SHIM:-$sim/build/nak-sm75/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so}" \
    taskset -c "${SIM_CPU_LIST:-0-7}" ./experiment "$mode" >render.log 2>&1 || code=$?
if [[ "$mode" == record-short ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'NVK_SIM_SBT_SHORT region=2 offset=64 data=16' render.log
    exit 0
fi
[[ $code == 0 ]] || exit "$code"
python3 -B "$tests/verify_rt_semantics.py" "$out" >verified.json
