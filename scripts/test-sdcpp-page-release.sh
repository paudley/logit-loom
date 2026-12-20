#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0

set -euo pipefail

# Builds and runs the model-free page-release check against the patched
# stable-diffusion.cpp tree. No model is loaded and no device is touched.
#
# usage: test-sdcpp-page-release.sh --source DIR --work DIR
#   --source  a directory outside the checkout that receives the patched source
#             (see prepare-sdcpp.sh --patch-only)
#   --work    a directory on a disk-backed filesystem for the scratch weight file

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
binary="${work_dir}/page_release_test"
"${CXX:-c++}" -std=c++17 -O1 -Wall -Wextra -Werror \
    -I "${source_dir}/src" \
    -o "${binary}" \
    "${repo_root}/native/stable-diffusion.cpp/tests/page_release_test.cpp"
"${binary}" "${work_dir}"
