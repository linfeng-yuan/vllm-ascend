#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
rank=${1:?first global rank}
stage=$(realpath "${2:?artifact directory}")
state=$(realpath -m "${3:?host-local output directory}")
weights=$(realpath "${MODEL_PATH:?model directory}")
deps=$(realpath "${RUNTIME_DEPENDENCIES:?directory with the verified DeepEP and TileKernels wheels}")
image=${BASE_IMAGE:?A5 base image}
wheel_dir=${WHEEL_DIRECTORY:?subdirectory with the wheel from the runtime commit}
bundle=${STACK_BUNDLE:?Git bundle containing the fork deployment commits}
mkdir -p "$state"

local_ranks=${NPU_PER_NODE:-8}
[[ $local_ranks == 8 || $local_ranks == 16 ]]
devices=()
for ((device=0; device<local_ranks; device++)); do
    test -c "/dev/davinci$device"
    devices+=("--device=/dev/davinci$device")
done
for path in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/uburma/* /dev/ummu/*; do
    if [[ -c $path ]]; then devices+=("--device=$path"); fi
done
runtime_args=()
for path in /usr/local/Ascend/firmware /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info \
    /etc/hdcBasic.cfg /etc/hccn.conf /etc/hixlep /lib/route.conf; do
    if [[ -e $path ]]; then runtime_args+=(-v "$path:$path:ro"); fi
done
if [[ ${NPU_LEGACY_PRIVILEGED:-0} == 1 ]]; then
    # Docker 18.09 driver initialization on the dedicated A5 hosts needs
    # the established eight-card container mode. Use only with a full lease.
    runtime_args+=(--privileged)
fi
for name in liburma_common.so.0 liburma.so.0; do
    if [[ -r /usr/lib64/$name ]]; then
        runtime_args+=(-v "$(realpath "/usr/lib64/$name"):/runtime/$name:ro")
    fi
done

"${CONTAINER_RUNTIME:-docker}" run -d --name "${CONTAINER_NAME:-dsv41-1207-stack}" --net host --ipc host --memory 512g \
    --cap-add SYS_NICE "${devices[@]}" "${runtime_args[@]}" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$stage:/stage:ro" -v "$state:/state" -v "$weights:/model:ro" -v "$deps:/deps:ro" \
    -e MODEL_PATH=/model -e NODE_DATA_IP -e DP_ADDRESS -e NPU_NIC_NAME -e STACK_COMMIT -e RECIPE_COMMIT -e NPU_PER_NODE \
    -e GPU_MEMORY_UTILIZATION -e DEEPEP_WHEEL -e TILEKERNELS_WHEEL -e VLLM_CORE_ARCHIVE \
    -e ENGRAM_RUNTIME_PRELOAD -e ENGRAM_RUNTIME_LIBRARY_PATH \
    --entrypoint bash "$image" -c '
    set -euo pipefail
    mkdir /state/fork
    tar -xzf /stage/fork-af4ef6ecf.tgz -C /state/fork
    git -C /state/fork fetch "/stage/$3" refs/heads/1207-stack
    test "$(git -C /state/fork rev-parse FETCH_HEAD)" = "${RECIPE_COMMIT:-$STACK_COMMIT}"
    git -C /state/fork reset --hard FETCH_HEAD
    while [[ ! -s /stage/$2/SHA256SUMS ]]; do sleep 3; done
    exec bash /state/fork/tools/dsv41_stack/run_node.sh "$1" "/stage/$2"
    ' run "$rank" "$wheel_dir" "$bundle"
