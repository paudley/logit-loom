#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0

set -euo pipefail

# Builds and runs the model-free check of the direct-convolution decision
# against the patched stable-diffusion.cpp tree. No model is loaded and no
# device is opened.
#
# usage: test-sdcpp-direct-conv.sh --source DIR --work DIR
#   --source  a directory outside the checkout that receives the patched source
#             (see prepare-sdcpp.sh --patch-only)
#   --work    a directory for the objects and the test program

usage() {
    echo "usage: $0 --source DIR --work DIR" >&2
}

source_dir=""
work_dir=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --source)
            source_dir="${2:-}"
            shift 2
            ;;
        --work)
            work_dir="${2:-}"
            shift 2
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done
if [[ -z "${source_dir}" || -z "${work_dir}" ]]; then
    usage
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"

"${script_dir}/prepare-sdcpp.sh" --source "${source_dir}" --patch-only --git-ceiling
mkdir -p -- "${work_dir}"
ggml="${source_dir}/ggml"
# The CMake build generates this header; the check needs only its names.
printf '#define GGML_VERSION "test"\n#define GGML_COMMIT "test"\n' > "${work_dir}/ggml-version.h"
common=(-O1 -D_GNU_SOURCE -I "${ggml}/include" -I "${ggml}/src" -I "${work_dir}")
objects=()
for unit in ggml.c ggml-alloc.c ggml-quants.c; do
    "${CC:-cc}" -std=c11 "${common[@]}" -c -o "${work_dir}/${unit}.o" "${ggml}/src/${unit}"
    objects+=("${work_dir}/${unit}.o")
done
for unit in ggml.cpp ggml-backend.cpp ggml-backend-meta.cpp ggml-threading.cpp gguf.cpp; do
    "${CXX:-c++}" -std=c++17 "${common[@]}" -c -o "${work_dir}/${unit}.o" "${ggml}/src/${unit}"
    objects+=("${work_dir}/${unit}.o")
done
binary="${work_dir}/conv_2d_matrix_test"
"${CXX:-c++}" -std=c++17 "${common[@]}" -Wall -Wextra -Werror \
    -I "${source_dir}/src" \
    -o "${binary}" \
    "${repo_root}/native/stable-diffusion.cpp/tests/conv_2d_matrix_test.cpp" \
    "${objects[@]}" -lm -lpthread
"${binary}"
