#!/bin/bash
set -euo pipefail

SCRIPT_DIR=/home/liuql/projects/graphics/run_sh
source "$SCRIPT_DIR/common_paths.sh"
activate_python_venv

MODE="${MODE:-sim}"
SIM_CPU_LIST="${SIM_CPU_LIST:-0-33}"
SIM_CPU_LIMIT=34

if [ -z "${CUDA_INSTALL_PATH:-}" ]; then
    echo "ERROR: CUDA not found. Please set CUDA_INSTALL_PATH first."
    exit 1
fi

if [ ! -f "$GPGPUSIM_ROOT/setup_environment" ]; then
    echo "ERROR: setup_environment not found: $GPGPUSIM_ROOT/setup_environment"
    exit 1
fi

if [ ! -x "$RAYTRACING_ROOT/build/linux/bin/RayTracer" ]; then
    echo "ERROR: RayTracer binary not found: $RAYTRACING_ROOT/build/linux/bin/RayTracer"
    echo "Hint: build RayTracingInVulkan first, or set RAYTRACING_ROOT."
    exit 1
fi

BIN_DIR="$RAYTRACING_ROOT/build/linux/bin"
RAYTRACER_BINARY="$BIN_DIR/RayTracer"
RUN_WORK_DIR="${GPGPUSIM_RUN_WORK_DIR:-$BIN_DIR}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKSPACE_ROOT/outputs}"
RUN_STARTED_AT="$(date +%s)"

prepare_run_work_dir() {
    if [ -z "${GPGPUSIM_RUN_WORK_DIR:-}" ]; then
        return 0
    fi

    RUN_WORK_DIR="$(python3 "$SCRIPT_DIR/prepare_run_work_dir.py" \
        --requested "$RUN_WORK_DIR" \
        --shared-bin "$BIN_DIR" \
        --raytracing-root "$RAYTRACING_ROOT")"
}

prepend_path_entry() {
    local entry="$1"
    local current="${2:-}"

    if [ -z "$entry" ] || [ ! -d "$entry" ]; then
        printf '%s' "$current"
        return 0
    fi

    python3 - "$entry" "$current" <<'PY'
import sys

entry = sys.argv[1]
current = sys.argv[2]
parts = [p for p in current.split(":") if p]
parts = [p for p in parts if p != entry]
parts.insert(0, entry)
print(":".join(parts), end="")
PY
}

remove_path_entry() {
    local entry="$1"
    local current="${2:-}"

    if [ -z "$entry" ] || [ -z "$current" ]; then
        printf '%s' "$current"
        return 0
    fi

    python3 - "$entry" "$current" <<'PY'
import sys

entry = sys.argv[1]
current = sys.argv[2]
parts = [p for p in current.split(":") if p and p != entry]
print(":".join(parts), end="")
PY
}

setup_sim_env() {
    local requested_mesa_root="${RAYTRACER_MESA_ROOT:-}"
    set +u
    source "$GPGPUSIM_ROOT/setup_environment"
    set -u
    if [ -n "$requested_mesa_root" ]; then
        export MESA_ROOT="${requested_mesa_root%/}/"
    fi
    activate_python_venv

    if [ -d "$CUDA_INSTALL_PATH/bin" ]; then
        export PATH="$(prepend_path_entry "$CUDA_INSTALL_PATH/bin" "${PATH:-}")"
        export PTXAS_CUDA_INSTALL_PATH="${PTXAS_CUDA_INSTALL_PATH:-$CUDA_INSTALL_PATH}"
    fi

    export GPGPUSIM_ROOT
    export MESA_ROOT

    if [ -d "$EMBREE_DIR/lib" ]; then
        export LD_LIBRARY_PATH="$GPGPUSIM_ROOT/lib:${EMBREE_DIR}/lib:${LD_LIBRARY_PATH:-}"
    else
        export LD_LIBRARY_PATH="$GPGPUSIM_ROOT/lib:${LD_LIBRARY_PATH:-}"
    fi

    if [ -f "$MESA_ROOT/build/src/gallium/targets/lavapipe/lvp_devenv_icd.x86_64.json" ]; then
        export VK_ICD_FILENAMES="$MESA_ROOT/build/src/gallium/targets/lavapipe/lvp_devenv_icd.x86_64.json"
    elif [ -f "$MESA_ROOT/lib/share/vulkan/icd.d/lvp_icd.x86_64.json" ]; then
        export VK_ICD_FILENAMES="$MESA_ROOT/lib/share/vulkan/icd.d/lvp_icd.x86_64.json"
    else
        echo "ERROR: Vulkan ICD file not found under $MESA_ROOT"
        exit 1
    fi

    export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-error}"
}

setup_native_env() {
    activate_python_venv

    if [ -n "${VULKAN_SDK:-}" ] && [ -d "$VULKAN_SDK" ]; then
        export PATH="$(prepend_path_entry "$VULKAN_SDK/bin" "${PATH:-}")"
        export LD_LIBRARY_PATH="$(prepend_path_entry "$VULKAN_SDK/lib" "${LD_LIBRARY_PATH:-}")"
        if [ -d "$VULKAN_SDK/etc/vulkan/explicit_layer.d" ]; then
            export VK_LAYER_PATH="$VULKAN_SDK/etc/vulkan/explicit_layer.d"
        fi
    fi

    export LD_LIBRARY_PATH="$(remove_path_entry "$GPGPUSIM_ROOT/lib" "${LD_LIBRARY_PATH:-}")"
    unset VK_ICD_FILENAMES
}

configure_sim_execution_mode() {
    local width height samples workload threshold requested

    width="${WIDTH:-16}"
    height="${HEIGHT:-16}"
    samples="${MAX_SAMPLES:-${SAMPLES:-2}}"
    workload=$((width * height * samples))
    threshold="${SIM_AUTO_FUNCTIONAL_THRESHOLD:-131072}"
    requested="${SIM_EXEC_MODE:-auto}"

    if [ -n "${PTX_SIM_MODE_FUNC:-}" ] && [ "$requested" = "auto" ]; then
        echo "SIM_MODE keeping user PTX_SIM_MODE_FUNC=$PTX_SIM_MODE_FUNC (workload=$workload)"
        return 0
    fi

    case "$requested" in
        auto)
            if [ "$workload" -gt "$threshold" ]; then
                export PTX_SIM_MODE_FUNC=1
                echo "SIM_MODE auto-selected functional simulation for workload=$workload (threshold=$threshold)"
            else
                export PTX_SIM_MODE_FUNC=0
                echo "SIM_MODE auto-selected performance simulation for workload=$workload (threshold=$threshold)"
            fi
            ;;
        func|functional)
            export PTX_SIM_MODE_FUNC=1
            echo "SIM_MODE forced functional simulation"
            ;;
        perf|performance|detailed)
            export PTX_SIM_MODE_FUNC=0
            echo "SIM_MODE forced performance simulation"
            ;;
        *)
            echo "ERROR: unsupported SIM_EXEC_MODE '$requested'. Use auto, func, or perf."
            exit 1
            ;;
    esac
}

validate_sim_cpu_list() {
    local cpu_count

    if ! command -v taskset >/dev/null 2>&1; then
        echo "ERROR: taskset is required to enforce the simulator CPU limit."
        exit 1
    fi

    if ! cpu_count="$(python3 - "$SIM_CPU_LIST" "$SIM_CPU_LIMIT" <<'PY'
import re
import sys

cpu_list = sys.argv[1]
limit = int(sys.argv[2])
cpus = set()

if not cpu_list:
    raise SystemExit("SIM_CPU_LIST must not be empty")

for item in cpu_list.split(","):
    if re.fullmatch(r"[0-9]+", item):
        cpus.add(int(item))
        continue
    match = re.fullmatch(r"([0-9]+)-([0-9]+)", item)
    if match is None:
        raise SystemExit(f"invalid SIM_CPU_LIST item: {item!r}")
    first, last = map(int, match.groups())
    if last < first:
        raise SystemExit(f"reversed SIM_CPU_LIST range: {item!r}")
    cpus.update(range(first, last + 1))

if len(cpus) > limit:
    raise SystemExit(
        f"SIM_CPU_LIST selects {len(cpus)} logical CPUs; maximum is {limit}"
    )

print(len(cpus))
PY
    )"; then
        echo "ERROR: invalid simulator CPU allocation '$SIM_CPU_LIST'."
        exit 1
    fi

    echo "SIM_CPU_AFFINITY list=$SIM_CPU_LIST logical_cpu_count=$cpu_count limit=$SIM_CPU_LIMIT"
}

check_ppm_integrity() {
    local ppm_path="$1"

    if [ -z "$ppm_path" ] || [ ! -f "$ppm_path" ]; then
        return 1
    fi

    python3 - "$ppm_path" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])

with path.open('r', encoding='ascii', errors='ignore') as f:
    tokens = []
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '#' in line:
            line = line.split('#', 1)[0].strip()
        if line:
            tokens.extend(line.split())

if len(tokens) < 4 or tokens[0] != 'P3':
    print(f"PPM_CHECK invalid format: {path}")
    sys.exit(2)

width = int(tokens[1])
height = int(tokens[2])
maxval = int(tokens[3])
actual_values = len(tokens) - 4
expected_values = width * height * 3
values = []
for token in tokens[4:4 + expected_values]:
    try:
        values.append(int(token))
    except ValueError:
        values.append(0)

nonzero_values = sum(1 for value in values if value != 0)
pixels = list(zip(values[0::3], values[1::3], values[2::3]))
nonblack_pixels = sum(1 for pixel in pixels if pixel != (0, 0, 0))
max_channel = max(values) if values else 0

status = "complete" if actual_values >= expected_values else "truncated"
print(
    f"PPM_CHECK {status}: {path} "
    f"(magic=P3 size={width}x{height} maxval={maxval} "
    f"values={actual_values}/{expected_values})"
)
print(
    f"PPM_CHECK stats: nonzero_values={nonzero_values}/{expected_values} "
    f"nonblack_pixels={nonblack_pixels}/{width * height} "
    f"max_channel={max_channel} all_black={int(nonblack_pixels == 0)}"
)

sys.exit(0 if status == "complete" else 3)
PY
}

convert_ppm_to_png() {
    local ppm_path="$1"
    local png_path
    local sanitized_ppm

    if [ -z "$ppm_path" ] || [ ! -f "$ppm_path" ]; then
        return 1
    fi

    png_path="${ppm_path%.ppm}.png"
    sanitized_ppm="$(mktemp "/tmp/raytracer-ppm-XXXXXX.ppm")"

    if ! python3 - "$ppm_path" "$sanitized_ppm" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

tokens = []
with src.open('r', encoding='ascii', errors='ignore') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '#' in line:
            line = line.split('#', 1)[0].strip()
        if line:
            tokens.extend(line.split())

if len(tokens) < 4 or tokens[0] != 'P3':
    raise SystemExit(f"Unsupported or invalid PPM format: {src}")

width = int(tokens[1])
height = int(tokens[2])
maxval = int(tokens[3])
expected = width * height * 3
raw_values = tokens[4:]

if maxval <= 0:
    maxval = 255

values = []
clamped_count = 0
for token in raw_values[:expected]:
    try:
        value = int(token)
    except ValueError:
        value = 0
        clamped_count += 1
    if maxval != 255:
        value = round(value * 255 / maxval)
    new_value = max(0, min(255, value))
    if new_value != value:
        clamped_count += 1
    values.append(new_value)

padded_count = 0
if len(values) < expected:
    padded_count = expected - len(values)
    values.extend([0] * padded_count)

with dst.open('w', encoding='ascii') as f:
    f.write(f"P3\n{width} {height}\n255\n")
    for i in range(0, expected, 3):
        f.write(f"{values[i]} {values[i + 1]} {values[i + 2]}\n")

print(
    f"PPM_SANITIZE saved: {dst} "
    f"(size={width}x{height} values={min(len(raw_values), expected)}/{expected} "
    f"clamped={clamped_count} padded={padded_count})"
)
PY
    then
        rm -f "$sanitized_ppm"
        return 1
    fi

    if command -v ffmpeg >/dev/null 2>&1; then
        ffmpeg -y -loglevel error -i "$sanitized_ppm" "$png_path"
        echo "PPM_CONVERT saved: $png_path"
        rm -f "$sanitized_ppm"
        return 0
    fi

    if command -v magick >/dev/null 2>&1; then
        magick "$sanitized_ppm" "$png_path"
        echo "PPM_CONVERT saved: $png_path"
        rm -f "$sanitized_ppm"
        return 0
    fi

    if command -v convert >/dev/null 2>&1; then
        convert "$sanitized_ppm" "$png_path"
        echo "PPM_CONVERT saved: $png_path"
        rm -f "$sanitized_ppm"
        return 0
    fi

    rm -f "$sanitized_ppm"
    echo "PPM_CONVERT missing converter tool (need ffmpeg, magick, or convert)"
    return 1
}

sync_gpgpusim_runtime_config() {
    local config_name config_dir entry

    if [ -n "${GPGPUSIM_RUNTIME_CONFIG_DIR:-}" ]; then
        config_name="${GPGPUSIM_RUNTIME_CONFIG:-custom-dir}"
        config_dir="$GPGPUSIM_RUNTIME_CONFIG_DIR"
    else
        config_name="${GPGPUSIM_RUNTIME_CONFIG:-SM75_RTX2060}"
        config_dir="$GPGPUSIM_ROOT/configs/tested-cfgs/$config_name"
    fi

    if [ -L "$config_dir" ] || [ ! -d "$config_dir" ]; then
        echo "ERROR: GPGPU-Sim config directory not found: $config_dir"
        exit 1
    fi

    if [ ! -f "$config_dir/gpgpusim.config" ]; then
        echo "ERROR: gpgpusim.config not found in runtime config directory: $config_dir"
        exit 1
    fi

    shopt -s dotglob nullglob
    for entry in "$config_dir"/*; do
        if [ -L "$entry" ] || [ ! -f "$entry" ]; then
            echo "ERROR: runtime config entries must be regular files: $entry"
            exit 1
        fi
        cp -f -- "$entry" "$RUN_WORK_DIR"/
    done
    shopt -u dotglob nullglob
}

collect_render_outputs() {
    mkdir -p "$OUTPUT_DIR"

    find "$RUN_WORK_DIR" -maxdepth 1 -type f \
        \( -name "*-SCENE.ppm" -o -name "*-SCENE.png" \) \
        -newermt "@$RUN_STARTED_AT" -exec cp -f {} "$OUTPUT_DIR"/ \;
}

report_latest_ppm() {
    local run_status="$?"
    local latest_ppm
    latest_ppm="$(python3 - "$RUN_WORK_DIR" "$RUN_STARTED_AT" <<'PY'
import pathlib
import sys

bin_dir = pathlib.Path(sys.argv[1])
started_at = int(sys.argv[2])

candidates = []
for path in bin_dir.glob("*-SCENE.ppm"):
    try:
        if int(path.stat().st_mtime) >= started_at:
            candidates.append(path)
    except FileNotFoundError:
        pass

if candidates:
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    print(latest)
PY
)"

    if [ -n "$latest_ppm" ]; then
        if check_ppm_integrity "$latest_ppm"; then
            if convert_ppm_to_png "$latest_ppm"; then
                collect_render_outputs
            else
                echo "PPM_CONVERT failed: $latest_ppm"
                if [ "$run_status" -eq 0 ]; then
                    run_status=5
                fi
            fi
        elif [ "$run_status" -eq 0 ]; then
            run_status=4
        fi
    else
        if [ "$run_status" -ne 0 ]; then
            echo "PPM_CHECK unavailable: RayTracer exited with status $run_status before producing a new *-SCENE.ppm"
        else
            echo "PPM_CHECK no new *-SCENE.ppm found for this successful run"
            run_status=4
        fi
    fi

    return "$run_status"
}

case "$MODE" in
    sim)
        setup_sim_env
        configure_sim_execution_mode
        validate_sim_cpu_list
        prepare_run_work_dir
        sync_gpgpusim_runtime_config
        trap report_latest_ppm EXIT INT TERM
        ;;
    native)
        setup_native_env
        prepare_run_work_dir
        ;;
    *)
        echo "ERROR: unsupported MODE '$MODE'. Use MODE=sim or MODE=native."
        exit 1
        ;;
esac

cd "$RUN_WORK_DIR"
raytracer_args=(
    "$RAYTRACER_BINARY"
    --scene "${SCENE:-0}"
    --bounces "${BOUNCES:-16}"
    --width "${WIDTH:-16}"
    --height "${HEIGHT:-16}"
    --samples "${SAMPLES:-2}"
    --max-samples "${MAX_SAMPLES:-${SAMPLES:-2}}"
)

if [ -n "${SHADER_TYPE:-}" ]; then
    raytracer_args+=(--shader-type "$SHADER_TYPE")
fi

if [ -n "${SHADOW_RAYS:-}" ]; then
    raytracer_args+=(--shadowrays "$SHADOW_RAYS")
fi

if [ "${RASTER:-0}" != "0" ]; then
    raytracer_args+=(--raster)
fi

launch_args=("${raytracer_args[@]}")
if [ "$MODE" = "sim" ]; then
    launch_args=(taskset -c "$SIM_CPU_LIST" /home/liuql/projects/graphics/tmp/host-speed-ab-20260922/affinity_guard "${launch_args[@]}")
fi

if [ "$MODE" = "sim" ] && [ "${SIM_SUPPRESS_PROCESS_STDOUT:-0}" = "1" ]; then
    echo "SIM_PROCESS_STDOUT filtered=1 final_lifecycle_preserved=1 stderr_preserved=1"
    "${launch_args[@]}" | awk '
        /^GPGPU-Sim RTCORE_KHR_SHADER_CCS_FINAL / ||
        /^GPGPU-Sim RTCORE_KHR_LIFECYCLE_FINAL / {
            print
            fflush()
        }
    '
else
    "${launch_args[@]}"
fi
