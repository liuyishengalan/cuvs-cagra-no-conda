#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

clean_path() {
  local result="" entry
  IFS=: read -ra entries <<< "${1:-}"
  for entry in "${entries[@]}"; do
    [[ -z "${entry}" || "${entry,,}" == *conda* || "${entry,,}" == *anaconda* ]] && continue
    result="${result:+${result}:}${entry}"
  done
  printf '%s' "${result}"
}

export PATH="$(clean_path "${PATH:-}")"
export LD_LIBRARY_PATH="$(clean_path "${LD_LIBRARY_PATH:-}")"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL
unset CMAKE_PREFIX_PATH PYTHONPATH PYTHONHOME

"${project_dir}/scripts/setup_deps.sh"

nvcc="$(command -v nvcc || true)"
[[ -n "${nvcc}" ]] || { echo "nvcc not found." >&2; exit 1; }
cuda_root="${CUDA_HOME:-$(cd -- "$(dirname -- "${nvcc}")/.." && pwd)}"

cmake -S "${project_dir}" -B "${project_dir}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="${cuda_root}" \
  -DCUVS_ROOT="${project_dir}/.deps/cuvs"
cmake --build "${project_dir}/build" --parallel
