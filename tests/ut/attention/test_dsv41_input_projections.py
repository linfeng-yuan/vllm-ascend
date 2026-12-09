# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import input_projections


def test_pack_qkv_preserves_projection_order_and_e8m0_bytes():
    in_width = input_projections.QKV_INPUT_WIDTH
    group = input_projections.MX_GROUP_SIZE

    def projection(width, marker):
        scales = torch.arange(width // group, dtype=torch.uint8) + marker
        return SimpleNamespace(
            weight=torch.full((width, in_width), marker, dtype=torch.uint8).view(torch.float8_e4m3fn),
            weight_scale=scales[:, None].expand(-1, in_width // group).contiguous(),
            bias=None,
        )

    qa = projection(input_projections.Q_A_WIDTH, 17)
    kv = projection(input_projections.SWA_KV_WIDTH, 91)
    packed, scale = input_projections.pack_qkv_weights(qa, kv)
    assert scale.stride(0) == 1
    raw = scale.contiguous().view(torch.uint8)
    start = input_projections.Q_A_WIDTH
    assert int(packed.view(torch.uint8)[0, 0]) == 17
    assert int(packed.view(torch.uint8)[start, 0]) == 91
    torch.testing.assert_close(raw[:start], qa.weight_scale.repeat_interleave(group, dim=0))
    torch.testing.assert_close(raw[start:], kv.weight_scale.repeat_interleave(group, dim=0))


def test_c2_fake_projection_uses_fp32_accumulation_output():
    with torch._subclasses.fake_tensor.FakeTensorMode():
        x = torch.empty((128, 5120), dtype=torch.bfloat16)
        weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
        result = input_projections.c2_project(x, weight)
    assert result.dtype == torch.float32 and result.shape == (128, 1024)


def test_projection_scan_matches_c2_rows_and_padded_decode_layout(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)
    native = Mock()
    native.get_dry_run.return_value = False
    dg = Mock(_C=native)

    input_projections.scan_projection_kernels(dg, 0, cache_only=True, c2_rows=3, qkv_rows=64)

    assert [call.args[0].shape[0] for call in dg.bf16_gemm_nt.call_args_list] == [1, 2, 3]
    for rows, call in zip((32, 64), dg.fp8_fp4_gemm_nt.call_args_list, strict=True):
        (source, scale), (weight, weight_scale), output = call.args
        assert source.shape == (rows, 5120)
        assert scale.dtype == torch.int16 and scale.stride() == (1, rows)
        assert weight.shape == (1792, 5120) and weight_scale.stride() == (1, 1792)
        assert output.dtype == torch.bfloat16 and output.device.type == "meta"
        assert call.kwargs == {"recipe": (1, 1, 32)}
    assert [call.args for call in native.set_projection_cache_only.call_args_list] == [(True,), (False,)]
    assert [call.args for call in native.set_dry_run.call_args_list] == [(True,), (False,)]


@pytest.mark.parametrize("decode_covered", [True, False])
def test_draft_projection_prepares_only_decode_weights(monkeypatch, decode_covered):
    scheme = SimpleNamespace(group_size=input_projections.MX_GROUP_SIZE, dynamic_mx_quant_scale_alg=0)
    projection = SimpleNamespace(_has_communication=False, _mxfp8_quant_method=scheme)
    projections = SimpleNamespace(cv_wq_a=projection, cv_wkv=projection, cv_wq_b=projection)
    weight = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(1280, input_projections.QKV_INPUT_WIDTH))
    attn = torch.nn.Module()
    attn.wq_a = SimpleNamespace(weight=weight)
    attn.wkv = object()
    attn.compressor = None
    attn.dsa_attn = SimpleNamespace(dsa_attn=SimpleNamespace(impl=projections))
    pack = Mock(return_value=(torch.empty(1), torch.empty(1)))
    monkeypatch.setattr(input_projections, "pack_qkv_weights", pack)
    monkeypatch.setattr(
        input_projections,
        "projection_cache_coverage",
        lambda _: input_projections.ProjectionCacheCoverage(0, decode_covered, True),
    )

    input_projections.prepare_flashmla_input_projections([SimpleNamespace(self_attn=attn)], decode_only=True)

    assert attn.flashmla_decode_qkv is decode_covered
    assert attn.flashmla_prefill_qkv is False
    if decode_covered:
        pack.assert_called_once_with(attn.wq_a, attn.wkv)
        assert attn.packed_qkv_weight is pack.return_value[0]
        assert attn.packed_qkv_scale is pack.return_value[1]
    else:
        pack.assert_not_called()
        assert not hasattr(attn, "packed_qkv_weight")
