"""MERaLiON model evaluator."""

import re
from typing import List, Optional

import numpy as np

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry


@EvaluatorRegistry.register("meralion")
class MERaLiONEvaluator(BaseEvaluator):
    """Evaluator for MERaLiON multilingual ASR models."""

    TARGET_SAMPLE_RATE = 16000
    PROMPT_TEMPLATE = (
        "Instruction: {query} \nFollow the text instruction based on the following audio: <SpeechHere>"
    )

    @property
    def name(self) -> str:
        return "meralion"

    @property
    def description(self) -> str:
        return "MERaLiON multilingual ASR model evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import HuggingFaceProvider
        return (HuggingFaceProvider,)

    @property
    def input_mode(self) -> str:
        return "array"

    def _load_model_impl(self, provider: "BaseProvider") -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        print(f"Loading MERaLiON model: {provider.model_id}")
        attn = "flash_attention_2" if getattr(provider, "use_flash_attention", False) else "eager"
        provider.extra_model_kwargs.setdefault("use_safetensors", True)
        provider.extra_model_kwargs.setdefault("attn_implementation", attn)
        self.model, self.processor = provider.load(
            model_cls=AutoModelForSpeechSeq2Seq,
            processor_cls=AutoProcessor,
        )
        self.device = provider.resolved_device()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    def _remove_speaker_tags(self, text: str) -> str:
        return re.sub(r"<Speaker\d+>:\s*", "", text).strip()

    def _get_prompt(self) -> str:
        query = "Please transcribe this speech."
        return self.PROMPT_TEMPLATE.format(query=query)

    def transcribe_batch_arrays(
        self,
        audio_batch: List[dict],
        language: Optional[str] = None,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> List[str]:
        prompt = self._get_prompt()
        conversation = [[{"role": "user", "content": prompt}]]
        chat_prompt = self.processor.tokenizer.apply_chat_template(
            conversation=conversation, tokenize=False, add_generation_prompt=True
        )

        transcriptions = []
        for audio in audio_batch:
            array = self._prepare_audio(audio)
            inputs = self.processor(text=chat_prompt, audios=array)
            for key, value in inputs.items():
                import torch
                if isinstance(value, torch.Tensor):
                    inputs[key] = value.to(self.device)
                    if value.dtype == torch.float32:
                        inputs[key] = inputs[key].to(next(self.model.parameters()).dtype)

            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

            generated_ids = outputs[:, inputs["input_ids"].size(1):]
            response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
            text = response[0].strip() if response else ""
            transcriptions.append(self._remove_speaker_tags(text))

            del inputs, outputs, generated_ids
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return transcriptions
