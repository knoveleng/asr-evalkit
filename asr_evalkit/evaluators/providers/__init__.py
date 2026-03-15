"""Evaluator providers — config + loader objects for model backends.

Two providers are available:

* :class:`HuggingFaceProvider` — HuggingFace Transformers models **and**
  NeMo ASR/SALM models.
* :class:`VLLMProvider` — vLLM-backed models (Qwen3-ASR).

Usage::

    from asr_evalkit.evaluators.providers import HuggingFaceProvider, VLLMProvider

    # HuggingFace / NeMo
    hf_provider = HuggingFaceProvider(
        model_id="openai/whisper-large-v3-turbo",
        device="cuda",
        use_fp16=True,
    )

    # vLLM
    vllm_provider = VLLMProvider(
        model_id="Qwen/Qwen3-ASR-1.7B",
        gpu_memory_utilization=0.7,
    )
"""

from asr_evalkit.evaluators.providers.base import BaseProvider
from asr_evalkit.evaluators.providers.huggingface import HuggingFaceProvider
from asr_evalkit.evaluators.providers.vllm import VLLMProvider
from asr_evalkit.evaluators.providers.nemo import NeMoProvider

__all__ = ["BaseProvider", "HuggingFaceProvider", "VLLMProvider", "NeMoProvider"]
