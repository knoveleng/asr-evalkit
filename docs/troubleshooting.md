# Troubleshooting

Common runtime issues and their fixes.

---

## `AssertionError: duplicate template name` (vLLM + system Python)

### Symptom

When running `bash scripts/evaluate_benchmarks.sh` **outside** a virtual environment, a vLLM-backed evaluator (e.g. `seallm_audio`, `qwen3_asr`) fails with:

```
File ".../torch/_inductor/kernel/flex_attention.py", line 786, in <module>
    flex_attention_template = TritonTemplate(...)
AssertionError: duplicate template name
```

or a variant naming `mm_scaled_grouped`.

### Root Cause

The error is caused by **stale kernel files left behind after a `torch` upgrade**. In recent torch versions, `torch/_inductor/kernel/flex_attention.py` and `flex_decoding.py` were moved into a new `kernel/flex/` subdirectory. If the old top-level files are not removed during the upgrade, both the old and new files get imported by `lowering.py`'s `import_submodule()` — each one registers a `TritonTemplate` with the same name, causing the assertion.

Files that may be stale in your system torch install:

| Stale file | Replaced by |
|---|---|
| `torch/_inductor/kernel/flex_attention.py` | `kernel/flex/flex_attention.py` |
| `torch/_inductor/kernel/flex_decoding.py` | `kernel/flex/flex_decoding.py` |
| `torch/_inductor/kernel/mm_scaled_grouped.py` | *(removed in newer torch)* |

### Fix

Locate your system torch install and back up / remove the stale files:

```bash
TORCH_KERNEL=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), '_inductor', 'kernel'))")
echo "Torch kernel dir: $TORCH_KERNEL"

# Back up stale files (rename so they are skipped by import_submodule)
for f in flex_attention.py flex_decoding.py mm_scaled_grouped.py; do
    [ -f "$TORCH_KERNEL/$f" ] && mv "$TORCH_KERNEL/$f" "$TORCH_KERNEL/$f.bak" && echo "Backed up $f"
done
```

Verify the fix:

```bash
python3 -c "from vllm import LLM; print('OK')"
```

> **Note:** This only affects the system-wide Python install. If you always run inside a virtual environment (which has a clean torch install), you will not hit this issue.

---

## `RuntimeError: Cannot re-initialize CUDA in forked subprocess` (vLLM v1)

### Symptom

```
RuntimeError: Cannot re-initialize CUDA in forked subprocess.
You must use the 'spawn' start method
```

### Root Cause

vLLM v1 spawns an internal `EngineCore` subprocess using its own multiprocessing context, controlled by the `VLLM_WORKER_MULTIPROC_METHOD` environment variable (default: `fork`). On Linux, `fork` fails when CUDA is already initialised in the parent process — which happens as a side-effect of `torch.cuda.is_available()` being called during CLI argument parsing.

### Fix (already applied in `VLLMProvider`)

`VLLMProvider.load()` now sets the env var automatically before calling `vllm.LLM()`:

```python
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
```

If you instantiate `VLLMProvider` directly (outside the CLI), you can also set it manually:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn python3 your_script.py
```

---

## `pydantic ValidationError: Model architectures [...] failed to be inspected`

### Symptom

```
pydantic_core.ValidationError: 1 validation error for ModelConfig
  Value error, Model architectures ['Qwen2AudioForConditionalGeneration'] failed to be inspected.
```

This error appears when using the **system vLLM** with a very early `Qwen2AudioForConditionalGeneration` model (like `SeaLLMs/SeaLLMs-Audio-7B`) while loading in the main process before the EngineCore subprocess is spawned.

### Fix

This error is resolved automatically once the `duplicate template name` stale-file issue above is fixed. The architecture inspection now succeeds because the model loader no longer hits the circular import that caused vLLM's registry to fail.

---

## `AttributeError: 'Phi4MMModel' object has no attribute 'prepare_inputs_for_generation'`

### Symptom

When loading `microsoft/Phi-4-multimodal-instruct`:

```
AttributeError: 'Phi4MMModel' object has no attribute 'prepare_inputs_for_generation'
```

### Root Cause

`Phi-4-multimodal-instruct`'s remote code (`modeling_phi4mm.py`) calls `peft.get_peft_model()` on `Phi4MMModel` inside its `__init__`. As of **peft ≥ 0.13**, `PeftModelForCausalLM.__init__` unconditionally accesses `base_model.prepare_inputs_for_generation` — but `Phi4MMModel` is a pure encoder backbone and has no such method.

### Fix (already applied in `phi4.py`)

`phi4.py` patches `PeftModelForCausalLM.__init__` at import time to inject a stub `prepare_inputs_for_generation` on any model that is missing it, before peft accesses it. No user action required.

If you see this outside the evaluator, you can apply the same fix manually:

```python
from peft import peft_model as pm

_original_init = pm.PeftModelForCausalLM.__init__

def _patched_init(self, model, peft_config, adapter_name="default", *args, **kwargs):
    if not hasattr(model, "prepare_inputs_for_generation"):
        model.prepare_inputs_for_generation = lambda input_ids, **kw: {"input_ids": input_ids, **kw}
    _original_init(self, model, peft_config, adapter_name, *args, **kwargs)

pm.PeftModelForCausalLM.__init__ = _patched_init
```

---

## `cudaErrorIllegalAddress` with Nemotron ASR streaming models

### Symptom

When evaluating `nvidia/nemotron-3.5-asr-streaming-0.6b` (or similar streaming models), the **first batch transcribes fine** but the **second batch crashes** with:

```
terminate called after throwing an instance of 'c10::AcceleratorError'
  what():  CUDA error: an illegal memory access was encountered
```

### Root Cause

The Nemotron streaming model uses a **cache-aware encoder architecture** that maintains internal CUDA state across calls. If `torch.cuda.empty_cache()` is called between batches (as other evaluators do in their `finally` blocks), it invalidates GPU memory that the model's internal caches expect to persist. The next `model.transcribe()` call accesses freed memory → crash.

### Fix

The `nemotron_asr` evaluator does **not** call `torch.cuda.empty_cache()` between batches. GPU teardown is handled by `BaseEvaluator.cleanup()` at exit. If you still encounter OOM errors, reduce `--batch-size`.

---

## `KeyError: 'audio'` when using `--dataset-source nemo`

### Symptom

```python
KeyError: 'audio'
```

in `nemo.py`'s `iterate_samples()` when passing a NeMo manifest via CLI.

### Root Cause

The CLI's `--audio-column` default was `"audio"` (HuggingFace convention), but NeMo manifests use `"audio_filepath"`.

### Fix (applied in `cli.py`)

The `--audio-column` flag now defaults to `None` and is source-aware: resolves to `"audio_filepath"` for `--dataset-source nemo`, and `"audio"` for HuggingFace datasets.

---

## `ValueError: Unknown prompt key: 'None'` with Nemotron ASR

### Symptom

```
ValueError: Unknown prompt key: 'None'. Available: ['en-US', 'en', ...]
```

### Root Cause

The Nemotron model's lhotse dataloader expects each sample to carry a language label (via `target_lang` manifest field), but NeMo's `transcribe()` pipeline strips custom fields during internal manifest reprocessing.

### Fix (applied in `nemotron_asr.py`)

The evaluator monkey-patches `_setup_transcribe_dataloader` to set `default_prompt_mode = "auto"` on the dataset, which bypasses per-sample language lookup and uses the language-agnostic prompt.
