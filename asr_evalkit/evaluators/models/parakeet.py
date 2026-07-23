"""NVIDIA Parakeet model evaluator (NeMo native file-path model)."""

from typing import List, Optional


from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry


@EvaluatorRegistry.register("parakeet")
class ParakeetEvaluator(BaseEvaluator):
    """Evaluator for NVIDIA Parakeet ASR models.

    ``input_mode = "filepath"`` — NeMo's ``model.transcribe()`` accepts
    absolute file paths directly.

    Provide a :class:`~asr_evalkit.evaluators.providers.HuggingFaceProvider`
    as the provider.  The provider's ``model_id`` and ``device`` are used;
    NeMo initialization (``ASRModel.from_pretrained``) is handled here.

    Example::

        from asr_evalkit import HuggingFaceProvider, ModelConfig
        provider = HuggingFaceProvider("nvidia/parakeet-tdt-0.6b-v2", device="cuda")
        model = ModelConfig(evaluator="parakeet", provider=provider)
    """

    @property
    def name(self) -> str:
        return "parakeet"

    @property
    def description(self) -> str:
        return "NVIDIA Parakeet ASR model evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import NeMoProvider
        return (NeMoProvider,)

    @property
    def input_mode(self) -> str:
        return "filepath"

    def _load_model_impl(self, provider: "BaseProvider") -> None:
        """Load Parakeet model via provider.

        The provider must be a ``NeMoProvider`` or compatible.
        """
        print(f"Loading Parakeet model: {provider.model_id}")
        self.model, _ = provider.load()
        self.device = provider.resolved_device()

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        """Pass file paths directly to NeMo — zero audio loading."""
        try:
            transcriptions = []
            import torch
            with torch.no_grad():
                outputs = self.model.transcribe(file_paths, batch_size=len(file_paths))
            # NeMo >= 1.21 returns (hypotheses_list, timestamps) tuple;
            # older versions return a flat list. Handle both.
            results = outputs[0] if isinstance(outputs, tuple) else outputs
            for output in results:
                if hasattr(output, "text"):
                    transcriptions.append(output.text)
                elif isinstance(output, str):
                    transcriptions.append(output)
                else:
                    transcriptions.append(str(output))
            return transcriptions
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()
