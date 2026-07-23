"""NVIDIA Canary model evaluator (NeMo native file-path model)."""

from typing import List, Optional


import torch
from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry
from asr_evalkit.evaluators.providers import NeMoProvider


@EvaluatorRegistry.register("canary")
class CanaryEvaluator(BaseEvaluator):
    """Evaluator for NVIDIA Canary ASR models.

    ``input_mode = "filepath"`` — NeMo model receives file paths.

    Tries SALM (multimodal backend, PyTorch ≥ 2.6) first, then falls back
    to ASRModel.  All NeMo loading logic lives here — the provider only
    supplies ``model_id`` and ``device``.

    Example::

        from asr_evalkit import HuggingFaceProvider, ModelConfig
        provider = HuggingFaceProvider("nvidia/canary-1b", device="cuda")
        model = ModelConfig(evaluator="canary", provider=provider)
    """

    @property
    def name(self) -> str:
        return "canary"

    @property
    def description(self) -> str:
        return "NVIDIA Canary English ASR model evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        return (NeMoProvider,)

    @property
    def input_mode(self) -> str:
        return "filepath"

    def _load_model_impl(self, provider: "BaseProvider") -> None:
        """Load Canary model via provider.

        The provider must be a ``NeMoProvider`` or compatible.
        """
        print(f"Loading Canary model: {provider.model_id}")
        self.model, _ = provider.load()
        self.device = provider.resolved_device()

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        try:
            return self._transcribe_files(file_paths)
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def _transcribe_files(self, file_paths: List[str]) -> List[str]:
        transcriptions = []
        with torch.no_grad():
            outputs = self.model.transcribe(file_paths, batch_size=len(file_paths))

        for o in outputs:
            transcriptions.append(o.text if hasattr(o, "text") else str(o))

        return transcriptions
