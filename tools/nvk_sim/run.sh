#!/usr/bin/env bash
set -euo pipefail
sim=$(cd "$(dirname "$0")/../.." && pwd)
launcher="$sim/../run_sh/run_raytracer.sh"
[[ -r "$launcher" ]] || launcher="$sim/../../run_sh/run_raytracer.sh"
launcher="${RAYTRACER_LAUNCHER:-$launcher}"
export GPGPUSIM_ROOT="$sim" MODE=sim SIM_BACKEND=nvk
# Use the same resolver as the ordinary launcher. Private builds may pass
# an explicit manifest or keep env.sh in the original source package.
source_package="$sim/build/nvk-sim-icd"
workspace="${WORKSPACE_ROOT:-$(cd -P -- "$(dirname "$launcher")/../.." && pwd -P)}"
components="$workspace/Simulator"
if [[ -d "$workspace/code/Simulator" ]]; then components="$workspace/code/Simulator"; fi
installed="${SIM_BUILD_ROOT:-$components/build/rt-sim}/nvk"
if [[ -z "${RAYTRACER_SIM_ICD:-}" && ! -f "$installed/env.sh" && -f "$source_package/env.sh" ]]; then
    export SIM_RUNTIME=source
fi
exec bash "$launcher" "$@"
