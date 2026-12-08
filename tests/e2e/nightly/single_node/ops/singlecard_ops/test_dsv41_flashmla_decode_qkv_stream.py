# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.dsa_v41 import dsv4_dsa_overlap_stream
from vllm_ascend.device.hardware_profile import supports_deepgemm_mega_mhc
from vllm_ascend.models.deepseek_v41.flashmla_kv import cache
from vllm_ascend.models.deepseek_v41.input_projections import (
    MX_GROUP_SIZE,
    Q_A_WIDTH,
    QKV_INPUT_WIDTH,
    SWA_KV_WIDTH,
    project_decode_qkv,
)


def test_flashmla_decode_qkv_auxiliary_stream_replay():
    if not supports_deepgemm_mega_mhc():
        pytest.skip("FlashMLA DeepGEMM QKV requires an Ascend 950 with 32 Cube cores")
    pytest.importorskip("tile_kernels")

    device = torch.device("npu")
    rows, page_rows, rotary_dim = 256, 128, 64
    packed_width = Q_A_WIDTH + SWA_KV_WIDTH
    hidden = torch.randn((rows, QKV_INPUT_WIDTH), device=device, dtype=torch.bfloat16)
    weight = torch.randn((packed_width, QKV_INPUT_WIDTH), device=device, dtype=torch.bfloat16)
    weight = (0.125 * weight).to(torch.float8_e4m3fn)
    scale = torch.full(
        (QKV_INPUT_WIDTH // (2 * MX_GROUP_SIZE), packed_width), 0x7F7F, device=device, dtype=torch.int16
    ).T
    positions = torch.arange(rows, device=device, dtype=torch.int32)
    slots = positions.clone()
    rope_table = torch.zeros((rows, rotary_dim), device=device, dtype=torch.float32)
    rope_table[:, : rotary_dim // 2] = 1
    kv_cache = torch.zeros(
        (rows // page_rows, page_rows, 1, cache.V41_FORMAT.bytes_per_token), device=device, dtype=torch.uint8
    )
    kv_norm = SimpleNamespace(
        weight=torch.ones(SWA_KV_WIDTH, device=device, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
    )
    q_b_weight = torch.randn((Q_A_WIDTH, rotary_dim), device=device, dtype=torch.bfloat16)
    streams = {}

    def write_kv(_attn, _metadata, values, positions):
        streams["kv"] = torch.npu.current_stream().stream_id
        cache.fused_norm_rope_write(kv_cache, slots, values, kv_norm, positions, rope_table)

    def q_b_matmul(query, _scale, *, bias):
        assert bias is None
        streams["q_b"] = torch.npu.current_stream().stream_id
        return query.view(torch.uint8).to(torch.bfloat16) @ q_b_weight

    attn = SimpleNamespace(
        packed_qkv_weight=weight,
        packed_qkv_scale=scale,
        q_norm=SimpleNamespace(
            weight=torch.ones(Q_A_WIDTH, device=device, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        dsa_attn=SimpleNamespace(
            dsa_attn=SimpleNamespace(impl=SimpleNamespace(cv_wq_b=SimpleNamespace(matmul=q_b_matmul)))
        ),
        wq_b=SimpleNamespace(bias=None),
        head_dim=rotary_dim,
    )
    impl = SimpleNamespace(
        role=SimpleNamespace(is_index_source=False),
        multistream_dsv4_dsa_overlap=False,
        _write_decode_swa=write_kv,
    )

    def run(multistream):
        impl.multistream_dsv4_dsa_overlap = multistream
        q, _ = project_decode_qkv(impl, attn, hidden, None, positions)
        return q, kv_cache.clone()

    serial = run(False)
    main_stream = torch.npu.current_stream().stream_id
    assert streams == {"q_b": main_stream, "kv": main_stream}
    streamed = run(True)
    assert streams == {"q_b": main_stream, "kv": dsv4_dsa_overlap_stream().stream_id}
    assert streams["q_b"] != streams["kv"]
    torch.testing.assert_close(streamed, serial, rtol=0, atol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = run(True)
    hidden.mul_(0.5)
    expected = run(False)
    kv_cache.zero_()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
