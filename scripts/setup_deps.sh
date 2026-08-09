#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
download_dir="${project_dir}/.deps/downloads"
cuvs_dir="${project_dir}/.deps/cuvs"
cuvs_version="26.06.00.182553"
dlpack_commit="365b823cedb281cd0240ca601aba9b78771f91a3"

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
  echo "Only Linux x86_64 is supported." >&2
  exit 1
}

nvcc="${CUDACXX:-$(command -v nvcc || true)}"
[[ -n "${nvcc}" ]] || { echo "nvcc not found." >&2; exit 1; }
cuda_major="$(${nvcc} --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n1)"

case "${cuda_major}" in
  12) sha256="1024d3f17ab000597f06e13ce3323c7af5776c892fa5164fdd60e537885a1062" ;;
  13) sha256="1bcd66ab4f4b73db7740860e1d15cef7e2642310a5ef83fb867841b33eb13269" ;;
  *) echo "CUDA ${cuda_major} is unsupported; use CUDA 12 or 13." >&2; exit 1 ;;
esac

archive="${download_dir}/libcuvs-${cuvs_version}-cuda${cuda_major}.tar.xz"
url="https://developer.download.nvidia.com/compute/cuvs/redist/libcuvs/linux-x86_64/libcuvs-linux-x86_64-${cuvs_version}_cuda${cuda_major}-archive.tar.xz"
marker="${cuvs_dir}/.version"
expected="${cuvs_version}-cuda${cuda_major}"

mkdir -p "${download_dir}"
if ! echo "${sha256}  ${archive}" | sha256sum --check --status 2>/dev/null; then
  curl -fL --retry 3 -o "${archive}.part" "${url}"
  mv "${archive}.part" "${archive}"
  echo "${sha256}  ${archive}" | sha256sum --check
fi

if [[ ! -f "${marker}" || "$(<"${marker}" 2>/dev/null || true)" != "${expected}" ]]; then
  rm -rf "${cuvs_dir}"
  mkdir -p "${cuvs_dir}/include/dlpack"
  tar -xJf "${archive}" -C "${cuvs_dir}" --strip-components=1
  curl -fL --retry 3 -o "${cuvs_dir}/include/dlpack/dlpack.h" \
    "https://raw.githubusercontent.com/dmlc/dlpack/${dlpack_commit}/include/dlpack/dlpack.h"
  printf '%s\n' "${expected}" > "${marker}"
fi

echo "cuVS ${expected} ready; using cluster RMM, RAPIDS Logger, and NCCL."
