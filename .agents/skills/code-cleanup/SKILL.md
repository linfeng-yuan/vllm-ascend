---
name: code-cleanup
description: Periodic anti-bloat cleanup and pre-PR hygiene skill for vllm-ascend and Ascend kernel plugins (inspired by SGLang code-cleanup and vLLM pr-checklist). Use before opening/refreshing a PR or during scheduled subdirectory cleanups.
---

# Code Cleanup & PR Hygiene Skill (`vllm-ascend`)

Keep core inference code readable, shallow, and maintainable under high-velocity AI-assisted development. Every cleanup must preserve exact runtime behavior and be verified on real NPU hardware when touching execution paths.

## 1. The 9 Anti-Bloat Rules

1. **Validate once at startup; never over-defend hot paths.**
   - Check hardware profile, TP/EP layout, quantization mode, and plugin ABI once in startup `Validate`.
   - Delete redundant `is_contiguous()`, `.shape`, `.dtype`, `.device`, `data_ptr()` guards and unreachable `try/except` fallbacks inside per-step decode/prefill hot loops.
   - Avoid defensive `getattr(obj, "attr", default)` / `hasattr(...)` on internal dataclasses or runtime state; use explicit typed fields. Keep `getattr` strictly at genuinely optional upstream boundaries.
2. **Do not add environment variables as safety blankets.**
   - Derive behavior from hardware profile, `VllmConfig` / `AscendConfig`, and runtime batch descriptors instead of inventing `VLLM_ASCEND_ENABLE_*` switches.
   - Any newly proposed env var must be explicitly justified and approved before merge.
3. **Keep imports visible and abstractions earned.**
   - Put imports at module scope; eliminate repeated per-function `from ... import ...` boilerplate (at most one lazy facade for optional external wheels).
   - Follow *"two concrete cases first, then abstract"*. Prefer one clear 60-line linear function over three single-use 20-line `_helper` wrappers.
4. **Prune low-signal and duplicate tests.**
   - Delete tautological ("1+1=2"), mock-only-checking-mocks, and duplicate tests.
   - Retain high-signal behavioral tests covering real failure modes: startup rejection of invalid configs, graph capture/release lifecycle (including exception paths), input-staging ordering invariants, and numerical/ABI contracts.
5. **Run periodic subdirectory cleanups backed by NPU verification.**
   - Scope each cleanup PR to a single subdirectory (`worker/v2/`, `models/<model>/`, `attention/`, `ops/`).
   - Remove dead branches, stale migration shims, silent exception swallowing, and duplicate helpers—never mix feature changes into a cleanup PR.
   - Verify zero functional and latency regressions on NPU before merging.
6. **Keep feature boundaries in directories, not rule docs.**
   - Group model- or hardware-specific code cleanly by functional submodule so agents do not scatter edits across unrelated core files.
7. **Separate author and reviewer models.**
   - Do not rely on the same model to both author and approve non-trivial refactors; run an independent model review focused on minimalism, readability, and runtime intrusion.
8. **Gate PRs before human review.**
   - Reject draft/untested PRs, speculative fixes for unreachable bugs, unmeasured performance claims, and overly intrusive runtime diffs (`model_runner.py`, `aclgraph_utils.py`, `speculator.py`).
9. **Push hardware/model megakernels out-of-tree via plugins.**
   - `vllm-ascend` owns vLLM integration, config validation, and graph lifecycle.
   - External kernel wheels (`dsv41_kernels`, vendor AOT libraries) own descriptor packing, multi-layer kernel orchestration, symbol self-checks, and AscendC/C++ kernels. Never leak internal kernel descriptor layouts or 50+ private kernel symbol names into `vllm-ascend`.

## 2. Pre-PR Quantitative Hygiene Audit

Run before requesting review on any PR touching `vllm_ascend/`:

```bash
# 1. Check total & upstream-file diff footprint
git diff --stat upstream-main...HEAD

# 2. Scan new/modified files for defensive anti-patterns
python3 -c '
import pathlib, re, subprocess, sys
files = subprocess.check_output(
    ["git", "diff", "--name-only", "--diff-filter=AM", "upstream-main...HEAD"], text=True
).splitlines()
pats = {
    "getattr/hasattr": r"\b(getattr|hasattr)\s*\(",
    "in_func_import":  r"^\s{4,}(?:from|import)\s+",
    "try_except":      r"^\s*try\s*:",
    "env_var":         r"os\.environ|getenv",
    "hot_shape_guard": r"\.(shape|dtype|device)\s*[!=]=|is_contiguous\s*\(",
}
for k, rx in pats.items():
    n = sum(len(re.findall(rx, pathlib.Path(f).read_text(errors="ignore"), re.M))
            for f in files if f.endswith(".py") and pathlib.Path(f).exists())
    print(f"{k:18s}: {n}")
'

# 3. Formatting, lint, types, and native unit tests
ruff check <changed-files>
ruff format --check <new-files>
pytest tests/ut/<targeted-suites>
```

## 3. Acceptance Checklist

- [ ] Zero new unjustified environment variables.
- [ ] Zero redundant hot-path `shape`/`dtype`/`is_contiguous` guards or defensive `getattr` chains on internal state.
- [ ] Upstream runtime hooks (`model_runner.py`, `aclgraph_utils.py`, `speculator.py`) are minimal, typed, and zero-overhead when the feature is disabled.
- [ ] Kernel-specific packing/orchestration lives in the external kernel plugin wheel, not in `vllm-ascend`.
- [ ] All targeted CPU unit tests + NPU accuracy & latency regression checks pass with recorded evidence.
