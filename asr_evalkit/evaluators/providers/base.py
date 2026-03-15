"""Base Provider interface.

All providers must inherit from :class:`BaseProvider` and implement
the :meth:`load` method to return an instantiated model and (optional)
processor. This enforces a strict **Factory Pattern** where Evaluators
never handle import logic or weight initialization themselves.

Device and dtype helpers are defined here so every provider and every
evaluator can call ``provider.resolved_device()`` and
``provider.resolved_dtype()`` uniformly, with no per-evaluator
introspection of model weights.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Tuple, Optional


class BaseProvider(ABC):
    """Abstract base class for all model loading providers.

    A Provider encapsulates configuration (device, dtype, memory limits)
    and the factory logic required to instantiate a model's weights into
    VRAM.

    Concrete helpers ``resolved_device()`` and ``resolved_dtype()`` are
    defined here so subclasses inherit a consistent API.  Individual
    providers override them only when their resolution logic differs from
    the default.
    """

    # Subclasses must declare this as a dataclass field.
    model_id: str
    revision: str = "main"

    # ------------------------------------------------------------------
    # Device / dtype resolution — concrete defaults, override as needed
    # ------------------------------------------------------------------

    def resolved_device(self) -> str:
        """Return the effective device string after CUDA availability check.

        Falls back to ``"cpu"`` if CUDA is unavailable, even when
        ``self.device == "cuda"``.

        Subclasses may override this to add custom logic (e.g. multi-GPU
        selection), but the default covers the vast majority of cases.
        """
        import torch
        device = getattr(self, "device", "cpu")
        return device if (torch.cuda.is_available() and device == "cuda") else "cpu"

    def resolved_dtype(self):
        """Return the ``torch.dtype`` for model weights.

        Default is ``torch.float32``.  Providers that support fp16/bf16
        (e.g. :class:`HuggingFaceProvider`) override this to honour their
        ``use_fp16`` and ``dtype_preference`` fields.
        """
        import torch
        return torch.float32

    # ------------------------------------------------------------------
    # Abstract factory
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self, model_cls: Optional[Any] = None, processor_cls: Optional[Any] = None) -> Tuple[Any, Any]:
        """Instantiate the model and optional processor.

        Evaluators call this method strictly to receive usable runtime objects.
        They must not attempt to load weights themselves based on provider properties.

        Parameters
        ----------
        model_cls:
            Optional class reference used by some providers (like HuggingFace)
            to construct the model (e.g. ``WhisperForConditionalGeneration``).
        processor_cls:
            Optional class reference to construct the processor/tokenizer.

        Returns
        -------
        Tuple[Any, Any]
            A tuple of ``(model, processor)``.
            If no processor exists (e.g. NeMo natively), the second element is ``None``.
        """
        pass
