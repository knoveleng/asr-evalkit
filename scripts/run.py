"""Python API example — ASR EvalKit.

Shows the three provider types (HuggingFace, vLLM, NeMo) and both dataset
loaders (HuggingFaceDataset and NeMoDataset).

Usage::
    python scripts/run.py
"""

from asr_evalkit import Runner, ModelConfig, NormalizerConfig
from asr_evalkit import HuggingFaceProvider, VLLMProvider, NeMoProvider
from asr_evalkit.datasets import HuggingFaceDataset, NeMoDataset

# =============================================================================
# 1. Provider — choose one and uncomment it
# =============================================================================

# -- HuggingFace (Whisper, MERaLiON, SeaLLMs-Audio, Phi-4, Qwen-Omni …) ------
# provider = HuggingFaceProvider(
#     model_id="openai/whisper-large-v3-turbo",
#     device="cuda",
#     use_fp16=True,
#     # use_flash_attention=True,   # requires flash-attn package
# )

# -- vLLM (Qwen3-ASR) ---------------------------------------------------------
# provider = VLLMProvider(
#     model_id="Qwen/Qwen3-ASR-0.6B",
#     gpu_memory_utilization=0.7,
# )

# -- NeMo (Parakeet, Canary) — works with filepath-based NeMo manifests -------
provider = NeMoProvider(
    model_id="nvidia/canary-1b",
    device="cuda",
)

model = ModelConfig(evaluator="canary", provider=provider)

# =============================================================================
# 2. Normalizer
# =============================================================================

normalizer = NormalizerConfig(remove_punctuation=True)

# =============================================================================
# 3. Dataset — choose one loader
# =============================================================================

# -- HuggingFace dataset: yields in-memory audio arrays ----------------------
hf_dataset = HuggingFaceDataset(
    "openslr/librispeech_asr",
    config="clean",
    split="test",
    max_samples=10,
    streaming=True,         # skips multi-GB download; recommended for large corpora
)

# -- NeMo manifest dataset: yields filepath references (no audio decoding) ----
# nemo_dataset = NeMoDataset(
#     "data/nemo_samples/manifest.jsonl",
#     audio_column="audio_filepath",  # default; NeMo standard key
#     text_column="text",             # default
#     max_samples=10,
# )

# =============================================================================
# 4. Evaluate
# =============================================================================

runner = Runner(model=model)
results = runner.run(dataset=hf_dataset, normalizer=normalizer, language=None)

Runner.print_results(results)

# Save full predictions + per-dataset summary JSON
runner.save(results, "results/example_output.json")
