#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
rank=${1:?global rank}
device=$((rank % ${NPU_PER_NODE:-8}))
local_ip=${NODE_DATA_IP:?node address on the HCCL data network}
nic=${NPU_NIC_NAME:?HCCL data interface}
export ASCEND_RT_VISIBLE_DEVICES=$device VLLM_HOST_IP=$local_ip HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic HCCL_SOCKET_IFNAME=$nic TP_SOCKET_IFNAME=$nic
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' HCCL_OP_EXPANSION_MODE=CCU_SCHED
export OMP_PROC_BIND=false OMP_NUM_THREADS=10 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FASTOKENS=1 VLLM_USE_DEEP_GEMM=1
export HCCL_BUFFSIZE=1600 HCCL_EXEC_TIMEOUT=2040 HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PROMETHEUS_MULTIPROC_DIR="/state/metrics-$rank"
mkdir -p "$PROMETHEUS_MULTIPROC_DIR" /state/profile

# Torch 2.10 Dynamo cannot trace the FlashMLA Prefill epoch object.
# Keep the full Decode ACLGraph while skipping Dynamo compilation.
compile='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,128,256],"max_cudagraph_capture_size":256}'
spec='{"num_speculative_tokens":3,"method":"dspark","enforce_eager":false,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.25}'
kv='{"kv_connector":"DecodeBenchConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0,"startup_fill":true}}'
engram='{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}'
extra='{"multistream_engram_overlap":false,"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"multistream_dsv4_dsa_overlap":true,"enable_force_eplb":true,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true},"finegrained_tp_config":{"lmhead_tensor_parallel_size":1},"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false},"enable_deepgemm_mega_gate":true,"enable_deepgemm_mhc_fp8_handoff":true,"deepgemm_mega_moe_low_latency":true}'
args=(
    vllm serve "${MODEL_PATH:?model directory}" --served-model-name dsv4_1
    --host "$local_ip" --port "$((19400 + device))"
    --data-parallel-size 16 --data-parallel-size-local 1 --data-parallel-rank "$rank"
    --data-parallel-address "${DP_ADDRESS:?leader data address}" --data-parallel-rpc-port 19430
    --tensor-parallel-size 1 --enable-expert-parallel
    --block-size 128 --max-model-len 139264 --max-num-seqs 64 --max-num-batched-tokens 1024
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}" --enable-prefix-caching --async-scheduling
    --quantization deepseek_v4_fp8 --language-model-only --trust-remote-code
    --tokenizer-mode deepseek_v41 --renderer-num-workers 4
    --tool-call-parser deepseek_v41 --enable-auto-tool-choice --reasoning-parser deepseek_v41
    --attention-backend FLASHMLA_MEGA_ATTN_DSV41 --linear-backend deep_gemm
    --sparse-indexer-topk-backend deep_select --kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'
    --compilation-config "$compile" --speculative-config "$spec" --kv-transfer-config "$kv"
    --engram-config "$engram" --additional-config "$extra"
)
if [[ $rank == 0 ]]; then
    args+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/state/profile","torch_profiler_with_stack":false,"ignore_frontend":true,"max_iterations":0}')
fi
printf '%q ' "${args[@]}" > "/state/argv-$rank.txt"
printf '\n' >> "/state/argv-$rank.txt"
exec "${args[@]}"
