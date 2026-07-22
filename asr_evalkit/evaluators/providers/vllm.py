"""vLLM provider — factory loader for vLLM-backed models.

:class:`VLLMProvider` holds configuration for models run via a vLLM-style
backend and implements the full :class:`BaseProvider` factory contract.
Calling :meth:`load` instantiates and returns the model object.

Example (generic vLLM ``LLM``)::

    from asr_evalkit.evaluators.providers import VLLMProvider

    provider = VLLMProvider(
        model_id="Qwen/Qwen3-ASR-1.7B",
        gpu_memory_utilization=0.7,
        max_model_len=4096,
    )
    model, _ = provider.load()  # uses vllm.LLM by default

Example (custom backend class, e.g. Qwen3ASRModel)::

    from qwen_asr import Qwen3ASRModel
    model, _ = provider.load(model_cls=Qwen3ASRModel.LLM)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Any, Tuple

from asr_evalkit.evaluators.providers.base import BaseProvider


@dataclass
class VLLMProvider(BaseProvider):
    """Config + loader for vLLM-backed models.

    Attributes
    ----------
    model_id:
        HuggingFace hub id or local path.
    device:
        ``"cuda"`` (CPU is not practical for vLLM; kept for consistency).
    gpu_memory_utilization:
        Fraction of GPU memory vLLM may use (0.0–1.0).
    max_model_len:
        Maximum sequence length.  ``None`` → model default.
    max_new_tokens:
        Maximum tokens to generate per sample (vLLM models, default: 4096).
    dtype:
        Weight dtype string (``"bfloat16"``, ``"float16"``, ``"float32"``).
    extra_llm_kwargs:
        Extra keyword arguments forwarded to the backend LLM constructor.
    """

    model_id: str
    revision: str = "main"
    device: str = "cuda"
    gpu_memory_utilization: float = 0.7
    max_model_len: Optional[int] = 8192
    max_new_tokens: int = 256
    dtype: str = "bfloat16"
    extra_llm_kwargs: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # dtype resolution — overrides BaseProvider default to convert dtype string
    # ------------------------------------------------------------------

    def resolved_dtype(self):
        """Return the torch dtype from the ``dtype`` string attribute.

        Overrides :meth:`BaseProvider.resolved_dtype` to convert
        the ``"bfloat16"`` / ``"float16"`` / ``"float32"`` string
        stored in :attr:`dtype` to the corresponding ``torch.dtype``.
        """
        import torch
        _map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return _map.get(self.dtype, torch.float32)

    def load(self, model_cls: Optional[Any] = None, processor_cls: Optional[Any] = None) -> Tuple[Any, Any]:

        """Instantiate a vLLM-backed model and return ``(model, None)``.

        Parameters
        ----------
        model_cls:
            LLM constructor class.  Defaults to ``vllm.LLM`` when ``None``.
            Pass a custom class (e.g. ``Qwen3ASRModel.LLM``) to use a
            backend-specific SDK that mirrors the vLLM ``LLM`` interface.
        processor_cls:
            Unused — vLLM models do not have a separate processor.
            Kept for :class:`BaseProvider` signature compatibility.

        Returns
        -------
        tuple[model, None]
        """
        if model_cls is None:
            try:
                from vllm import LLM
                model_cls = LLM
            except ImportError:
                raise ImportError(
                    "vLLM is not installed. Install with: pip install vllm"
                )

        llm_kwargs: dict = {
            "model": self.model_id,
            "revision": self.revision,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            **self.extra_llm_kwargs,
        }
        if self.max_model_len is not None:
            llm_kwargs["max_model_len"] = self.max_model_len

        # vLLM v1 spawns an internal EngineCore subprocess via its own
        # multiprocessing context (NOT Python's global start method).
        # It reads VLLM_WORKER_MULTIPROC_METHOD to decide fork vs spawn.
        # Default is 'fork', which fails when CUDA is already initialized in
        # the parent process (e.g. from torch.cuda.is_available() during
        # CLI arg parsing).  Force 'spawn' so the child starts clean.
        import os
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        print(f"Loading vLLM model: {self.model_id} (dtype={self.dtype})")
        model = model_cls(**llm_kwargs)
        print(f"vLLM model loaded on: {self.device}")
        return model, None

    def __repr__(self) -> str:
        return (
            f"VLLMProvider(model_id={self.model_id!r}, "
            f"gpu_memory_utilization={self.gpu_memory_utilization})"
        )
