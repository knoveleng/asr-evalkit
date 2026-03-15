"""Whisper model evaluator."""

from typing import List, Optional

import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry


@EvaluatorRegistry.register("whisper")
class WhisperEvaluator(BaseEvaluator):
    """Evaluator for OpenAI Whisper models."""

    TARGET_SAMPLE_RATE = 16000
    MAX_AUDIO_LENGTH = 480000  # 30 s @ 16 kHz

    @property
    def name(self) -> str:
        return "whisper"

    @property
    def description(self) -> str:
        return "OpenAI Whisper ASR model evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import HuggingFaceProvider
        return (HuggingFaceProvider,)

    @property
    def input_mode(self) -> str:
        return "array"

    def _load_model_impl(self, provider: "BaseProvider") -> None:
        """Load Whisper model and processor via provider."""
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model, self.processor = provider.load(
            model_cls=WhisperForConditionalGeneration,
            processor_cls=WhisperProcessor,
        )
        self.device = provider.resolved_device()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    def transcribe_batch_arrays(
        self,
        audio_batch: List[dict],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        arrays = []
        for audio in audio_batch:
            arr = self._prepare_audio(audio)
            arrays.append(arr[:self.MAX_AUDIO_LENGTH])

        inputs = self.processor(
            arrays, sampling_rate=self.TARGET_SAMPLE_RATE,
            return_tensors="pt", padding=True,
        )
        features = inputs.input_features.to(self.device, dtype=self.model.dtype)
        if features.shape[-1] < 3000:
            features = torch.nn.functional.pad(features, (0, 3000 - features.shape[-1]))

        gen_kwargs: dict = {"max_new_tokens": 444, "num_beams": 1,
                            "condition_on_prev_tokens": False}
        if language is not None:
            gen_kwargs["language"] = language

        with torch.no_grad():
            predicted_ids = self.model.generate(features, **gen_kwargs)

        transcriptions = self.processor.batch_decode(
            predicted_ids, skip_special_tokens=True, decode_with_timestamps=False
        )

        del inputs, features, predicted_ids
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return transcriptions
