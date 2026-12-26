#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0

set -euo pipefail

# Builds and runs the model-free check of the direct convolution against the
# patched stable-diffusion.cpp tree: it builds graphs of the shipped layers. No model is loaded and no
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
    if [[ $# -lt 2 ]]; then
        usage
        exit 2
    fi
    case "$1" in
        --source)
            source_dir="$2"
            shift 2
            ;;
        --work)
            work_dir="$2"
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
flags=(-O0 -w -D_GNU_SOURCE -DGGML_MAX_NAME=160 -ffunction-sections -fdata-sections
    -I "${ggml}/include" -I "${ggml}/src" -I "${work_dir}"
    -I "${source_dir}" -I "${source_dir}/src" -I "${source_dir}/src/core"
    -I "${source_dir}/include" -I "${source_dir}/thirdparty")
objects=()
compile() {
    local compiler="$1" standard="$2" unit="$3"
    local object="${work_dir}/${unit//\//_}.o"
    "${compiler}" "-std=${standard}" "${flags[@]}" -c -o "${object}" "${source_dir}/${unit}"
    objects+=("${object}")
}
for unit in ggml.c ggml-alloc.c ggml-quants.c; do
    compile "${CC:-cc}" c11 "ggml/src/${unit}"
done
for unit in ggml.cpp ggml-backend.cpp ggml-backend-meta.cpp ggml-threading.cpp gguf.cpp; do
    compile "${CXX:-c++}" c++17 "ggml/src/${unit}"
done
for unit in ggml_extend.cpp ggml_tensor_utils.cpp ggml_runner.cpp ggml_extend_backend.cpp \
    compute_workspace.cpp ggml_graph_cut.cpp util.cpp; do
    compile "${CXX:-c++}" c++17 "src/core/${unit}"
done
# The layers reach loading, scheduling and compute code that the check never
# calls, so those symbols stay unresolved instead of linking a whole backend.
binary="${work_dir}/direct_conv_test"
"${CXX:-c++}" -std=c++17 "${flags[@]}" -no-pie -o "${binary}" \
    "${repo_root}/native/stable-diffusion.cpp/tests/direct_conv_test.cpp" "${objects[@]}" \
    -Wl,--gc-sections -Wl,--unresolved-symbols=ignore-all -lm -lpthread
"${binary}"
