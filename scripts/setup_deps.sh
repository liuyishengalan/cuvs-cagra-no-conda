#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
download_dir="${project_dir}/.deps/downloads"
cuvs_dir="${project_dir}/.deps/cuvs"
cuvs_version="26.06.00.182553"
rmm_version="26.6.0"
logger_version="0.3.0"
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

installed=""
[[ -f "${marker}" ]] && installed="$(<"${marker}")"
if [[ "${installed}" != "${expected}" ]]; then
  rm -rf "${cuvs_dir}"
  mkdir -p "${cuvs_dir}/include/dlpack"
  tar -xJf "${archive}" -C "${cuvs_dir}" --strip-components=1
  curl -fL --retry 3 -o "${cuvs_dir}/include/dlpack/dlpack.h" \
    "https://raw.githubusercontent.com/dmlc/dlpack/${dlpack_commit}/include/dlpack/dlpack.h"
  printf '%s\n' "${expected}" > "${marker}"
fi

python="$(command -v python3 || true)"
[[ -n "${python}" ]] || { echo "python3 is required to download RMM wheels." >&2; exit 1; }
"${python}" -m pip --version >/dev/null 2>&1 || {
  echo "python3 pip is required to download RMM wheels." >&2
  exit 1
}

download_wheel() {
  local package="$1" pattern="$2"
  if ! compgen -G "${download_dir}/${pattern}" >/dev/null; then
    "${python}" -m pip download --no-deps --disable-pip-version-check \
      --dest "${download_dir}" --extra-index-url https://pypi.nvidia.com "${package}"
  fi
}

download_wheel "librmm-cu${cuda_major}==${rmm_version}" \
               "librmm_cu${cuda_major}-${rmm_version}-*.whl"
download_wheel "rapids-logger==${logger_version}" \
               "rapids_logger-${logger_version}-*.whl"

wheel_dir="${project_dir}/.deps/wheels"
rm -rf "${wheel_dir}"
mkdir -p "${wheel_dir}"
for wheel in \
  "${download_dir}"/librmm_cu"${cuda_major}"-"${rmm_version}"-*.whl \
  "${download_dir}"/rapids_logger-"${logger_version}"-*.whl; do
  "${python}" -m zipfile -e "${wheel}" "${wheel_dir}"
done
cp -a "${wheel_dir}/librmm/lib64/librmm.so" "${cuvs_dir}/lib/"
cp -a "${wheel_dir}/rapids_logger/lib64/librapids_logger.so" "${cuvs_dir}/lib/"

echo "cuVS ${expected}, RMM, and RAPIDS Logger ready; NCCL is provided by the cluster."
