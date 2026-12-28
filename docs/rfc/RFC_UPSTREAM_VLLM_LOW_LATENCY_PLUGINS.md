# RFC — One optional DecodeStepBackend for vLLM

Draft for upstream discussion. The interface below is proposed. The Ascend
reference implementation currently uses its own worker adapters.

## Problem

A model can fuse layers in forward, but the worker still owns the input batch,
captured output lifetime, verification and the handoff to the next draft step.
For DeepSeek V4.1 with TP8 and five DSpark proposals, one request consumes six
target rows and five draft rows. A chunked prompt can also end with six rows.
Only the scheduler and model together can decide whether staging is legal.

## Reuse the existing selection path

In vLLM 0.36.0 and main, `VllmConfig._resolve_specialized_decode_switch`
(`vllm/config/vllm.py`, lines 3400 and 3435 respectively) already reconciles `--monokernel`
and `additional_config.decode_backend`. Keep the existing plugin loading
mechanisms and ModelRegistry. The selected model can expose one optional method.

```python
def get_decode_backend(self, vllm_config: VllmConfig) -> DecodeStepBackend | None:
    ...
```

Resolve once per worker. The default path needs no backend or vendor imports.
Validate an explicit request before packing weights. Reject incompatible
hardware, topology, ABI or graph mode at that point. Bind live model and sampler
views after loading, then check attention builders when set_attn creates them.
A missing required capability must stop startup.

## One step interface

Use concrete default methods that decline each operation. Bind them once.
The names below describe responsibilities. Exact upstream buffer types remain
open for review.

| Optional operation | Success | Declined |
| --- | --- | --- |
| `try_stage_inputs(step)` | Return prepared inputs for an eligible batch | Return None before writing shared buffers and run ordinary input preparation |
| `try_sample(step, outputs)` | Return the standard sampler result and accepted counts | Materialize any pending tail before ordinary logits processing |
| `try_postprocess(step, result)` | Return True after updating state once and publishing draft readiness | Return False and let the runner perform the update |
| `capture_outputs(descriptor, outputs)` | Return pinned tensors and deferred work for the captured descriptor | Return None with ordinary outputs ready to consume |

A step ends on success or exception. Clear readiness on both exits. Never retry
a partially applied state update. Keep capture records with the graph manager
and drop them on release, including on recapture with the same descriptor.
The reference uses one target graph and a separate draft graph. There is no
context-length split or additional graph key.

## Extend the DSpark draft model protocol

The AMD implementation in `vllm/models/deepseek_v41/amd/dspark.py` (lines
458–478 on main) already implements `compute_draft_logits`, `markov_embed`,
`markov_bias` and `compute_confidence`. Allow a draft model to consume prepared
rows and provide fused sequential sampling alongside those operations. Missing
capabilities use existing DSpark preparation and sampling. Keep the worker in
charge of scheduling and request order.

This would retire Ascend's overrides of `_prepare_graph_replay`,
`_prepare_graph_forward`, `_run_model` and `_sample_sequential`. Ask AMD
maintainers whether the same interface removes any duplicated work. The AMD
path is a precedent for model specialization, not a confirmed consumer.

## Implementation boundary and migration

Ascend owns ACL streams, metadata builders, weight layouts and communication.
The executable `vllm_ascend/patch/worker/patch_decode_specialization.py`
temporarily binds the graph factory used by the vLLM GPU worker during KV
initialization. Importing the patch leaves the original binding intact. The
scope restores its caller's binding even if allocation fails. This assumes
serialized worker initialization. Retire the substitution when the platform
can supply a graph manager factory directly.

Five existing Ascend worker patches remain relevant to the migration.

| Patch | Boundary to preserve |
| --- | --- |
| `patch_model_runner.py` | KV initialization constructs the graph manager and calls set_attn. Keep PCP dispatch and KV copying independent of step selection. |
| `patch_dspark.py` | Match the loader's same-checkpoint quantization and PP embedding sharing when validating weights. |
| `patch_input_batch.py` | Keep draft readiness on AscendInputBatch until the step protocol can own it. |
| `patch_attn_utils.py` | Consume negotiated block sizes and bound KV tables without changing allocation. |
| `patch_model_state.py` | Use the selected model state for Engram inputs and preserve encoder graph and embedding handling. |

The wheel's `runtime/contracts.py` declares typed structural views, framework
contract 1 and a frozen DeferredTail. Its Python source imports neither vLLM
package. It still depends on specific fields, including private reads. Startup
checks field availability and versions. CPU tests cover handoff behavior.
The wheel owns weak caches and pending tails, writes supplied tensor buffers,
uses `set_draft_step_plan` and restores `do_not_compile` when a decorated model
exposes it. Current Ascend DSpark models have no such decorator.
These dependencies need review on every upstream upgrade.

Land default-path parity tests before migrating staging or sampling. Compare
replay with full metadata reconstruction, test capture, release and recapture,
and check that prompt tails, unsupported batches and structured outputs decline
safely. Retire local adapters only after equivalent upstream coverage.

## Reproduction and limits

| Source | Local revision |
| --- | --- |
| vLLM 0.36.0 | `770a0d5eab903ce8c34f7fd24334cb190dabae94` |
| vLLM verified main | `15ed2a49b51113cbb94e5f10b1c2ad35ef31a034` |
| vLLM Ascend PR #27451 | `8d6f84a9579b552f9b21ba3dd80c97d107c877f8` |
| Kernel plugin | `c648acae07a1cc83b8426930c0183cf0ddc2ff59` |

Run from the corresponding checkout with its test dependencies installed.
The plugin suite uses CPU PyTorch and a C++ compiler for ABI checks.

```bash
# vLLM
git grep -n _resolve_specialized_decode_switch -- vllm/config/vllm.py
git grep -n -E 'compute_draft_logits|markov_embed|markov_bias|compute_confidence' -- vllm/models/deepseek_v41/amd/dspark.py
# Kernel plugin
python -m pytest -q tests --ignore=tests/npu
# vLLM Ascend
git diff --shortstat a0453b4c HEAD --diff-filter=M -- vllm_ascend
python -m pytest -q tests/ut/test_dsv41_specialized_decode_backend.py
```

Existing Ascend production files changed by +371/-45 relative to the merge
base `a0453b4c`. Local worker checks used isolated
dependencies. Full framework CI and device validation remain pending.
No performance claims are made. For a device comparison, pin model and wheel
revisions, hardware, topology, prompts, sampling seed and capture configuration.
Report output agreement, acceptance, peak memory and latency distributions for
both the default and specialized paths.

## Appendix — Optional graph variants

Revisit variants only if a separate workload demonstrates a reproducible gain
after capture time and memory costs. Evaluate an optional descriptor dimension
with isolated pools and explicit release tests in that separate proposal.
