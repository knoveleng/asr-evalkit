"""HuggingFace Transformers provider.

:class:`HuggingFaceProvider` is a **config + loader** object for HuggingFace
Transformers models.  It centralises the common loading logic (dtype, device,
flash attention) without leaking model-specific knowledge.

NeMo models (Parakeet, Canary) also receive a ``HuggingFaceProvider`` so they
can read ``model_id``, ``device``, and ``use_fp16`` from a single object too —
but the actual NeMo ``ASRModel``/``SALM`` loading lives in the evaluator
subclass, not here.

Example (HF model)::

    from asr_evalkit.evaluators.providers import HuggingFaceProvider
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    provider = HuggingFaceProvider("openai/whisper-large-v3-turbo", device="cuda", use_fp16=True)
    device, model, processor = provider.load(WhisperForConditionalGeneration, WhisperProcessor)

Example (NeMo model — provider is used for config only)::

    provider = HuggingFaceProvider("nvidia/parakeet-tdt-0.6b-v2", device="cuda")
    # The evaluator reads provider.model_id / provider.resolved_device() internally
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Any, Tuple

from asr_evalkit.evaluators.providers.base import BaseProvider


@dataclass
class HuggingFaceProvider(BaseProvider):
    """Config + loader for HuggingFace Transformers models.

    Also acts as a generic config carrier for NeMo models — the evaluator
    calls :meth:`resolved_device` / :meth:`resolved_dtype` and then does the
    NeMo-specific loading itself.

    Attributes
    ----------
    model_id:
        HuggingFace hub id or local path.
    device:
        ``"cuda"`` or ``"cpu"`` (auto-falls-back to CPU if CUDA unavailable).
    use_fp16:
        Load weights in half precision (``float16`` / ``bfloat16``).
    use_flash_attention:
        Enable Flash Attention 2.
    trust_remote_code:
        Forward ``trust_remote_code=True`` to ``from_pretrained``.
    dtype_preference:
        ``"float16"`` (default) or ``"bfloat16"``.
    extra_model_kwargs:
        Extra kwargs forwarded to the model's ``from_pretrained``.
    extra_processor_kwargs:
        Extra kwargs forwarded to the processor's ``from_pretrained``.
    """

    model_id: str
    revision: str = "main"
    device: str = "cuda"
    use_fp16: bool = False
    use_flash_attention: bool = False
    trust_remote_code: bool = True
    dtype_preference: str = "float16"
    extra_model_kwargs: dict = field(default_factory=dict)
    extra_processor_kwargs: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # dtype resolution — overrides BaseProvider default to honour fp16 flags
    # ------------------------------------------------------------------

    def resolved_dtype(self):
        """Return the torch dtype based on ``use_fp16`` and ``dtype_preference``.

        Overrides :meth:`BaseProvider.resolved_dtype` to support
        ``float16`` / ``bfloat16`` when ``use_fp16=True`` and CUDA is available.
        """
        import torch
        dev = self.resolved_device()
        if self.use_fp16 and dev == "cuda":
            return torch.bfloat16 if self.dtype_preference == "bfloat16" else torch.float16
        return torch.float32

    # ------------------------------------------------------------------
    # HuggingFace loader
    # ------------------------------------------------------------------

    def load(self, model_cls: Optional[Any] = None, processor_cls: Optional[Any] = None) -> Tuple[Any, Any]:
        """Load a HuggingFace Transformers model and optional processor.

        Parameters
        ----------
        model_cls:
            Transformers model class.
        processor_cls:
            Processor / tokenizer class, or ``None``.

        Returns
        -------
        tuple[model, processor | None]
            ``(model, processor)``
        """
        device = self.resolved_device()
        dtype = self.resolved_dtype()

        if self.use_fp16 and device == "cuda":
            print(f"Loading in {dtype} precision on {device}...")

        model_kwargs = {
            "low_cpu_mem_usage": True,
            "revision": self.revision,
            **self.extra_model_kwargs,
        }
        if self.use_fp16 and device == "cuda":
            model_kwargs["dtype"] = dtype
        if self.trust_remote_code:
            model_kwargs["trust_remote_code"] = True
        if self.use_flash_attention and device == "cuda":
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("Using flash_attention_2...")

        model = model_cls.from_pretrained(self.model_id, **model_kwargs)
        model = model.to(device)
        model.eval()

        processor = None
        if processor_cls is not None:
            proc_kwargs = {
                "revision": self.revision,
                **self.extra_processor_kwargs
            }
            if self.trust_remote_code:
                proc_kwargs["trust_remote_code"] = True
            processor = processor_cls.from_pretrained(self.model_id, **proc_kwargs)

        print(f"Model loaded on: {device}")
        return model, processor

    def __repr__(self) -> str:
        return (
            f"HuggingFaceProvider(model_id={self.model_id!r}, device={self.device!r}, "
            f"use_fp16={self.use_fp16})"
        )
