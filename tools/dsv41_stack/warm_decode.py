# SPDX-License-Identifier: Apache-2.0
"""Prepare and verify the runtime's required Decode projection coverage."""

import argparse
import time

import torch

from vllm_ascend.models.deepseek_v41.input_projections import (
    C2_SMALL_MAX_ROWS,
    DECODE_QKV_MAX_ROWS,
    load_deepgemm,
    scan_projection_kernels,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("projection", choices=("c2", "qkv", "wo"))
    args = parser.parse_args()
    projection = args.projection
    coverage = {
        "c2_rows": C2_SMALL_MAX_ROWS if projection == "c2" else 0,
        "qkv_rows": DECODE_QKV_MAX_ROWS if projection == "qkv" else 0,
        "wo": projection == "wo",
    }
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    dg = load_deepgemm()
    started = time.monotonic()
    scan_projection_kernels(dg, device, cache_only=False, **coverage)
    scan_projection_kernels(dg, device, cache_only=True, **coverage)
    print(f"Verified Decode projection {projection} in {time.monotonic() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
