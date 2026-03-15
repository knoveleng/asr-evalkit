"""Qwen3-ASR model evaluator (vLLM / qwen-asr backend)."""

from typing import List, Optional


from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry


@EvaluatorRegistry.register("qwen3_asr")
class Qwen3ASREvaluator(BaseEvaluator):
    """Evaluator for Qwen3-ASR via the ``qwen-asr`` + vLLM backend.

    Requires a :class:`~asr_evalkit.evaluators.providers.VLLMProvider`
    as the provider object.  Loading is delegated to ``provider.load()``
    via the :class:`BaseProvider` factory contract.

    Optional provider ``extra_llm_kwargs`` keys:

    - ``use_forced_aligner`` (bool, default ``False``): enable word timestamps.
    - ``forced_aligner_model`` (str): hub id of the aligner checkpoint.
    """

    TARGET_SAMPLE_RATE = 16000

    @property
    def name(self) -> str:
        return "qwen3_asr"

    @property
    def description(self) -> str:
        return "Qwen3-ASR multilingual ASR evaluator (vLLM)"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import VLLMProvider
        return (VLLMProvider,)

    @property
    def input_mode(self) -> str:
        return "filepath"

    def _load_model_impl(self, provider) -> None:
        """Load Qwen3-ASR via the ``qwen-asr`` SDK.

        Required package: ``pip install -U 'qwen-asr[vllm]'``
        """
        try:
            from qwen_asr import Qwen3ASRModel
        except ImportError:
            raise ImportError(
                "The 'qwen-asr' package is required for Qwen3ASREvaluator. "
                "Install: pip install -U 'qwen-asr[vllm]'"
            )

        print(f"Loading Qwen3-ASR model: {provider.model_id}")

        # Read post-load state from provider before load() may mutate extra_llm_kwargs.
        self.device = provider.resolved_device()
        self.max_new_tokens = getattr(provider, "max_new_tokens", 4096)
        self.max_model_len = getattr(provider, "max_model_len", 8192)

        # Handle optional forced-aligner config — pop before provider.load()
        # so they are not forwarded as unknown kwargs to the LLM constructor.
        use_forced_aligner: bool = provider.extra_llm_kwargs.pop("use_forced_aligner", False)
        forced_aligner_model: str = provider.extra_llm_kwargs.pop(
            "forced_aligner_model", "Qwen/Qwen3-ForcedAligner-0.6B"
        )
        self.use_forced_aligner = use_forced_aligner

        if use_forced_aligner:
            import torch
            _dtype = torch.bfloat16 if provider.dtype == "bfloat16" else torch.float32
            provider.extra_llm_kwargs["forced_aligner"] = forced_aligner_model
            provider.extra_llm_kwargs["forced_aligner_kwargs"] = {
                "dtype": _dtype,
                "device_map": "cuda:0",
            }
            print(f"Using forced aligner: {forced_aligner_model}")

        # Inject Qwen3-ASR-specific kwargs before delegating to the provider factory.
        provider.extra_llm_kwargs.setdefault("max_inference_batch_size", 128)
        provider.extra_llm_kwargs.setdefault("max_new_tokens", self.max_new_tokens)

        # Delegate to VLLMProvider.load() — the single loading seam.
        self.model, _ = provider.load(model_cls=Qwen3ASRModel.LLM)
        print(f"Qwen3-ASR loaded via vLLM on: {self.device}")

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        languages = [language] * len(file_paths) if language is not None else None

        transcribe_kwargs: dict = {"audio": file_paths, "language": languages}
        if self.use_forced_aligner:
            transcribe_kwargs["return_time_stamps"] = True

        results = self.model.transcribe(**transcribe_kwargs)
        transcriptions = [r.text for r in results]

        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()

        return transcriptions
