"""NeMo ASR model provider.

Loads NeMo ``ASRModel`` checkpoints (Parakeet, Canary, …) onto the
requested device and returns ``(model, None)`` for the evaluator.

Example::

    from asr_evalkit.evaluators.providers import NeMoProvider

    provider = NeMoProvider(model_id="nvidia/parakeet-tdt-0.6b-v2", device="cuda")
    model, _ = provider.load()
"""

from __future__ import annotations

from typing import Tuple, Optional, Any
from dataclasses import dataclass

from asr_evalkit.evaluators.providers.base import BaseProvider


@dataclass
class NeMoProvider(BaseProvider):
    """Config + loader for NeMo ASRModel checkpoints.

    Attributes
    ----------
    model_id:
        NeMo HuggingFace hub id or local ``.nemo`` file path.
    device:
        ``"cuda"`` or ``"cpu"``. Falls back to CPU if CUDA is unavailable.

    Notes
    -----
    ``resolved_device()`` and ``resolved_dtype()`` are inherited from
    :class:`BaseProvider` — NeMo manages precision internally so
    ``resolved_dtype()`` always returns ``torch.float32``.
    """

    model_id: str
    revision: str = "main"
    device: str = "cuda"

    def load(self, model_cls: Optional[Any] = None, processor_cls: Optional[Any] = None) -> Tuple[Any, Any]:
        """Load a NeMo ASRModel onto the target device.

        Parameters
        ----------
        model_cls / processor_cls:
            Unused — kept for :class:`BaseProvider` signature compatibility.

        Returns
        -------
        tuple[ASRModel, None]
        """
        # Numba / llvmlite compatibility patch
        try:
            import llvmlite.binding
            if hasattr(llvmlite.binding, "initialize"):
                llvmlite.binding.initialize = lambda: True
        except ImportError:
            pass

        try:
            # NumPy 2.0 compatibility: np.sctypes was removed but NeMo still references it.
            import numpy as _np
            if not hasattr(_np, "sctypes"):
                _np.sctypes = {
                    "int":     [_np.int8, _np.int16, _np.int32, _np.int64],
                    "uint":    [_np.uint8, _np.uint16, _np.uint32, _np.uint64],
                    "float":   [_np.float16, _np.float32, _np.float64],
                    "complex": [_np.complex64, _np.complex128],
                    "others":  [bool, object, bytes, str, _np.void],
                }

            import nemo.collections.asr as nemo_asr
            model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_id)
            print(f"Loaded NeMo ASRModel: {self.model_id}")
        except Exception as e:
            raise RuntimeError(f"Failed to load NeMo model '{self.model_id}': {e}") from e

        resolved = self.resolved_device()
        model = model.cuda() if resolved == "cuda" else model.cpu()
        model.eval()
        print(f"Model loaded on: {resolved}")
        return model, None

    def __repr__(self) -> str:
        return f"NeMoProvider(model_id={self.model_id!r}, device={self.device!r})"
