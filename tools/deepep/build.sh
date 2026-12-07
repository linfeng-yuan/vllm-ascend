#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
set -euo pipefail

# Keep the host extension tied to the Torch/CANN ABI of the target image.
deepep_revision=a161447ba0baa06731397443d419166f88d31e97
deepjit_revision=b1221a174422116944f8566287786b54e1ed32f6
tilekernels_revision=370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18

output=$(realpath -m "${1:?usage: build.sh WHEEL_DIRECTORY}")
sdk=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}
toolchain="$sdk/tools/hcc/bin/aarch64-target-linux-gnu"
export CC=${CC:-"$toolchain-gcc"} CXX=${CXX:-"$toolchain-g++"}
if [[ "$CXX" == "$toolchain-g++" ]]; then
    # The SDK compiler uses a sysroot. DeepJIT also needs the image's elfutils headers.
    export CPPFLAGS="${CPPFLAGS:+$CPPFLAGS }-idirafter /usr/include"
fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$output"

checkout() {
    local repo=$1 revision=$2 destination=$3
    git init -q "$destination"
    git -C "$destination" fetch -q --depth=1 "https://github.com/deepseek-ai/$repo.git" "$revision"
    git -C "$destination" checkout -q --detach FETCH_HEAD
}

checkout DeepEP-Ascend "$deepep_revision" "$scratch/DeepEP-Ascend"
git -C "$scratch/DeepEP-Ascend" submodule update --init --depth 1 -- third-party/deep_jit
test "$(git -C "$scratch/DeepEP-Ascend/third-party/deep_jit" rev-parse HEAD)" = "$deepjit_revision"

# The 2.10 torch_npu ABI has the ACL capture query but not the newer C++ helper.
# Force-include the matching helper only when the installed torch_npu lacks it.
torch_npu_dir=$(python3 -c 'from importlib.util import find_spec; print(next(iter(find_spec("torch_npu").submodule_search_locations)))')
graph_header="$torch_npu_dir/include/torch_npu/csrc/core/npu/NPUGraphsUtils.h"
test -r "$graph_header"
if ! grep -q 'isStreamCapturingMayInitCtx' "$graph_header"; then
    compat=$(realpath "$(dirname "$0")/torch_npu_capture_compat.h")
    export CPPFLAGS="${CPPFLAGS:+$CPPFLAGS }-include $compat"
fi
export MAX_JOBS=${MAX_JOBS:-2}
# Keep the SDK's C++20 runtime private to DeepEP. Triton's system clang
# needs the distro's libstdc++ when it compiles its runtime helpers.
export LDFLAGS="${LDFLAGS:+$LDFLAGS }-static-libstdc++ -Wl,--exclude-libs,libstdc++.a"
export LD_LIBRARY_PATH="$sdk/tools/hcc/aarch64-target-linux-gnu/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir "$output" "$scratch/DeepEP-Ascend"

# TileKernels upstream packages its Ascend Engram gate for Python 3.12+.
if python3 -c 'import sys; raise SystemExit(sys.version_info < (3, 12))'; then
    checkout TileKernels "$tilekernels_revision" "$scratch/TileKernels"
    python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir "$output" "$scratch/TileKernels"
fi
