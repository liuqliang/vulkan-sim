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
    image-size) defines=(-DIMAGE_SIZE=1) ;;
    image-size-array) defines=(-DBAD_IMAGE_SIZE=1) ;;
    ssbo-length) defines=(-DSSBO_LENGTH=1) ;;
    ssbo-packed) defines=(-DSSBO_LENGTH=1 -DPACKED_RECORD=1) ;;
    ssbo-array) defines=(-DSSBO_ARRAY=1) ;;
    ssbo-atomic) defines=(-DATOMIC=1) ;;
    ssbo-atomic-signed) defines=(-DATOMIC_SIGNED=1) ;;
    ssbo-atomic-order) defines=(-DATOMIC=1 -DATOMIC_BAD=1) ;;
    texture-array) defines=(-DTEX_ARRAY=1) ;;
    texture-offset) defines=(-DTEX_ARRAY=1 -DTEX_OFFSET=1) ;;
    texture-cube) defines=(-DTEX_CUBE=1) ;;
    identity) defines=(-DIDENTITY=1) ;;
    proc|proc-swap|proc-invalid|proc-short|proc-wide)
        defines=(-DCALLABLE=1 -DRECORD=1 -DPROCEDURAL=1)
        if [[ "$mode" == proc-wide ]]; then defines+=(-DWIDE_ATTRIBUTE=1); fi
        glslangValidator --target-env vulkan1.2 -V "${defines[@]}" "$tests/semantics.rint" -o intersect.spv
        glslangValidator --target-env vulkan1.2 -V "${defines[@]}" "$tests/semantics.rcall" -o call.spv
        glslangValidator --target-env vulkan1.2 -V "${defines[@]}" -DCHILD=1 "$tests/semantics.rcall" -o child.spv ;;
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
if [[ "$mode" == proc* ]]; then
    for file in *.spv; do spirv-val --target-env vulkan1.2 "$file"; done
fi
if [[ "$mode" == image-size* || "$mode" == ssbo-* || "$mode" == texture-* ]]; then
    spirv-val --target-env vulkan1.2 ray.spv
    spirv-dis ray.spv -o ray.spvasm
    if [[ "$mode" == image-size* ]]; then
        grep -q 'OpImageQuerySize ' ray.spvasm
    elif [[ "$mode" == texture-* ]]; then
        grep -q 'OpImageSampleExplicitLod' ray.spvasm
    elif [[ "$mode" == ssbo-atomic* ]]; then
        grep -q 'OpAtomic' ray.spvasm
    elif [[ "$mode" == ssbo-array ]]; then
        grep -q 'OpCapability StorageBufferArrayNonUniformIndexing' ray.spvasm
        grep -q 'OpArrayLength ' ray.spvasm
    else
        [[ $(grep -c 'OpArrayLength ' ray.spvasm) == 2 ]]
    fi
fi
cp "$sim"/configs/tested-cfgs/SM75_RTX2060/{gpgpusim.config,config_turing_islip.icnt} .
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" GPGPUSIM_ROOT="$sim" MESA_ROOT="$out/mesa/"
export SIM_PROFILE=${SIM_PROFILE:-optimized}
eval "$(python3 "$scripts/simulator_profile.py")"
export VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" NOUVEAU_CHIPSET=1b6
export VULKAN_SIM_NAK_MODE=timing VULKAN_SIM_RT_FRONTEND=nvk PTX_SIM_MODE_FUNC=0
export VULKAN_SIM_NAK_TRACE=1 VULKAN_SIM_NAK_TRACE_FILE="$out/issue" VULKAN_SIM_STORAGE_IMAGE_AUDIT=1
export VULKAN_SIM_RT_EVENT_TRACE="$out/events"
export VULKAN_SIM_NAK_DEPENDENCY_TRACE=1 VULKAN_SIM_TEST_ORDINARY_LSU_ORDER=1
ulimit -c 0
code=0
LD_PRELOAD="${VULKAN_SIM_NVK_SHIM:-$sim/build/nak-sm120/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so}" \
    taskset -c "${SIM_CPU_LIST:-0-7}" ./experiment "$mode" >render.log 2>&1 || code=$?
if [[ "$mode" == texture-offset ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'requires_combined_2d_array_or_cube_explicit_lod' render.log
    exit 0
fi
if [[ "$mode" == ssbo-atomic-order ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'requires_device_relaxed_ssbo_rmw' render.log
    exit 0
fi
if [[ "$mode" == image-size-array ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'phase=rt_nir reason=requires_2d_storage_image_size' render.log
    exit 0
fi
if [[ "$mode" == proc-wide ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'NVK_SIM_UNSUPPORTED hit_attribute_bytes=48 limit=32' render.log
    exit 0
fi
if [[ "$mode" == proc-short || "$mode" == proc-invalid ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    if [[ "$mode" == proc-short ]]; then
        grep -q 'NVK_SIM_SBT_SHORT region=2 offset=64 data=32' render.log
    else
        grep -q 'NVK_SIM_SBT_INVALID region=3 offset=128' render.log
    fi
    exit 0
fi
if [[ "$mode" == record-short ]]; then
    [[ $code == 1 && ! -e result.bin && ! -s issue ]]
    grep -q 'NVK_SIM_STAGE_SET first=0 declared=6 compiled=5 mask=0x3b' render.log
    grep -q 'NVK_SIM_SBT_SHORT region=2 offset=64 data=16' render.log
    exit 0
fi
[[ $code == 0 ]] || exit "$code"
python3 -B "$tests/verify_rt_semantics.py" "$out" >verified.json
