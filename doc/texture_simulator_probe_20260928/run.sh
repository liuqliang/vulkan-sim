#!/usr/bin/env bash
set -eo pipefail

probe_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$probe_dir/../.." && pwd)"
export CUDA_INSTALL_PATH="${CUDA_INSTALL_PATH:-/usr/local/cuda-11.8}"
source "$repo_root/setup_environment" >/dev/null
set -u
cd "$repo_root"
exec python3 "$probe_dir/run_probe.py" "$@"
