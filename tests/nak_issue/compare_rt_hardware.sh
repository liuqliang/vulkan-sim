#!/usr/bin/env bash
# Run the exact one-warp programs from run_rt_semantics.sh on the named GPU host.
# Inputs are only the test executable and SPIR-V. Never send a negative case.
set -euo pipefail
tests=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${1:?usage: compare_rt_hardware.sh CAPTURE_DIR SSH_HOST}")
host=${2:?Vulkan host required}
cd "$root"
modes=(flags identity callfirst calllast empty record record-swap)
inputs=()
for mode in "${modes[@]}"; do
    [[ $(<"$mode/mode") == "$mode" ]]
    inputs+=("$mode/experiment" "$mode"/*.spv)
done
mkdir hardware
sha256sum "${inputs[@]}" >hardware/inputs.sha256
tar czf - "${inputs[@]}" hardware/inputs.sha256 |
    ssh -F "$HOME/.ssh/config" -o BatchMode=yes -o ConnectTimeout=12 "$host" '
        set -eu
        dir=$(mktemp -d /tmp/nvk-p1.XXXXXXXX)
        echo "$dir" >&2
        cd "$dir"
        tar xzf -
        sha256sum --check hardware/inputs.sha256 >&2
        export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
        for m in flags identity callfirst calllast empty record record-swap; do
            (cd "$m" && ./experiment "$m" >&2)
            mv "$m/result.bin" "$m.bin"
        done
        tar czf - *.bin
    ' 2>hardware/device.log | tar xzf - -C hardware --no-same-owner
[[ $(grep -c '^DEVICE NVIDIA GeForce RTX 5060 ' hardware/device.log) == 7 ]]
for mode in "${modes[@]}"; do
    python3 -B "$tests/verify_rt_semantics.py" "$mode" --hardware "hardware/$mode.bin" |
        tee "hardware/$mode.json"
done
