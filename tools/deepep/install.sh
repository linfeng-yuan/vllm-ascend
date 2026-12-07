#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash "$(dirname "$0")/build.sh" /opt/engram-wheels

python3 -m pip install --no-deps /opt/engram-wheels/*.whl
python3 - <<'PYTHON'
import inspect

import torch_npu
from deep_ep import EngramBuffer
from tile_kernels.engram import engram_gate_fwd, fused_weight

assert "use_tma_aligned_col_major_sf" in inspect.signature(EngramBuffer.fetch).parameters
PYTHON
