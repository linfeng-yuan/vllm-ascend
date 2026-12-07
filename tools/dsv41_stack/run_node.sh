#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
first_rank=${1:?first global rank, 0 or 8}
wheel_dir=$(realpath "${2:?verified build output directory}")
script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$script_dir" rev-parse --show-toplevel)
local_ranks=${NPU_PER_NODE:-8}
[[ $local_ranks == 8 || $local_ranks == 16 ]]
(( first_rank >= 0 && first_rank % local_ranks == 0 && first_rank + local_ranks <= 16 ))
[[ $(git -C "$root" remote get-url origin) == https://github.com/linfeng-yuan/vllm-ascend.git ]]
[[ $(git -C "$root" rev-parse HEAD) == "${RECIPE_COMMIT:-${STACK_COMMIT:?expected fork commit}}" ]]
git -C "$root" diff --exit-code HEAD
[[ ! -e /etc/hccl_rootinfo.json ]]
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HCCL_INTRA_ROCE_ENABLE HCCL_ALGO PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

if [[ -n ${ENGRAM_STDCXX:-} ]]; then
    test -r "$ENGRAM_STDCXX"
    export LD_PRELOAD="$ENGRAM_STDCXX${LD_PRELOAD:+:$LD_PRELOAD}"
fi

[[ $(cat "$wheel_dir/source-commit.txt") == "$STACK_COMMIT" ]]
if [[ -n ${RECIPE_COMMIT:-} ]]; then
    # A node recipe can change only launch and profiling scripts.
    git -C "$root" diff --exit-code "$STACK_COMMIT" "$RECIPE_COMMIT" -- . ':(exclude)tools/dsv41_stack'
fi
(cd "$wheel_dir" && sha256sum -c SHA256SUMS)
shopt -s nullglob
wheels=("$wheel_dir"/vllm_ascend-*.whl)
[[ ${#wheels[@]} == 1 ]]
python3 -m pip install --no-deps --no-index "${wheels[0]}" "${DEEPEP_WHEEL:?HBM Engram wheel}" "${TILEKERNELS_WHEEL:?TileKernels wheel}"
# The base provides the pinned Torch/CANN ABI. Install a separate immutable
# vLLM core only when its archive is provided.
if [[ -n ${VLLM_CORE_ARCHIVE:-} ]]; then
    mkdir -p /state/vllm-core
    tar -xzf "$VLLM_CORE_ARCHIVE" --strip-components=1 -C /state/vllm-core
    VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0 \
        python3 -m pip install --no-deps --no-build-isolation -e /state/vllm-core
fi
export VLLM_VERSION=0.35.0 PYTHONUNBUFFERED=1 TORCH_GLOO_LAZY_INIT=1
export DG_JIT_CACHE_DIR=/state/dg-jit EP_JIT_CACHE_DIR=/state/ep-jit
export TILELANG_CACHE_DIR=/state/tilelang-cache TRITON_CACHE_DIR=/state/triton-cache VLLM_CACHE_ROOT=/state/vllm-cache
mkdir -p "$DG_JIT_CACHE_DIR" "$EP_JIT_CACHE_DIR" "$TILELANG_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
{
    git -C "$root" rev-parse HEAD
    cat "$wheel_dir/source-commit.txt" "$wheel_dir/SHA256SUMS"
    sha256sum "$DEEPEP_WHEEL" "$TILEKERNELS_WHEEL"
    if [[ -n ${VLLM_CORE_ARCHIVE:-} ]]; then sha256sum "$VLLM_CORE_ARCHIVE"; fi
    python3 - <<'PY'
from importlib.metadata import version
import acl
import torch
import vllm
import vllm_ascend
from deep_ep import EngramBuffer
from vllm.v1.attention.backends.registry import AttentionBackendEnum
assert AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
torch.npu.set_device(0)
print("NPU preflight", torch.npu.current_device())
from vllm_ascend.third_party.deepgemm import load_deepgemm
native_dg = load_deepgemm()._C
assert callable(native_dg.set_projection_cache_only)
assert issubclass(native_dg.ProjectionCacheMiss, Exception)
print("DeepGEMM projection cache API verified")
for package in ("vllm", "vllm-ascend", "torch", "torch-npu", "tilelang", "tile_kernels", "deep_ep"):
    print(package, version(package))
print("import paths", vllm.__file__, vllm_ascend.__file__, acl.__file__, EngramBuffer)
PY
} | tee /state/provenance.txt

pids=()
cleanup() {
    if ((${#pids[@]})); then kill -TERM "${pids[@]}" 2>/dev/null || true; fi
}
trap cleanup EXIT
for ((rank=first_rank; rank<first_rank+local_ranks; rank++)); do
    bash "$script_dir/serve_rank.sh" "$rank" >/state/rank"$rank".log 2>&1 &
    pids+=("$!")
done
wait -n "${pids[@]}"
