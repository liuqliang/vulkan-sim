#!/usr/bin/env bash
set -euo pipefail
sim=$(cd "$(dirname "$0")/../.." && pwd)
export GPGPUSIM_ROOT="$sim" SIM_RUNTIME=source MODE=sim SIM_BACKEND=nvk
export RAYTRACER_SIM_ICD="${RAYTRACER_SIM_ICD:-$sim/build/nvk-sim-icd/nvk_sim.json}"
export VULKAN_SIM_ARTIFACT_DIR="${VULKAN_SIM_ARTIFACT_DIR:-${RAYTRACER_MESA_ROOT:-$(dirname "$RAYTRACER_SIM_ICD")/work}}"
launcher="$sim/../run_sh/run_raytracer.sh"
[[ -r "$launcher" ]] || launcher="$sim/../../run_sh/run_raytracer.sh"
shim="${VULKAN_SIM_NVK_SHIM:-$sim/build/nak-sm75/src/nouveau/drm-shim/libnouveau_noop_drm_shim.so}"
test -r "$shim"
export NOUVEAU_CHIPSET=162 VULKAN_SIM_NAK_MODE=timing VULKAN_SIM_RT_FRONTEND=nvk
export SIM_PROCESS_LD_PRELOAD="${SIM_PROCESS_LD_PRELOAD:+$SIM_PROCESS_LD_PRELOAD:}$shim"
exec bash "${RAYTRACER_LAUNCHER:-$launcher}" "$@"
