"""Qwen2.5-Omni model evaluator."""

from typing import List, Optional


from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor


@EvaluatorRegistry.register("qwen_omni")
class QwenOmniEvaluator(BaseEvaluator):
    """Evaluator for Qwen2.5-Omni multimodal ASR models."""

    TARGET_SAMPLE_RATE = 16000

    @property
    def name(self) -> str:
        return "qwen_omni"

    @property
    def description(self) -> str:
        return "Qwen2.5-Omni multimodal ASR evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import HuggingFaceProvider
        return (HuggingFaceProvider,)

    @property
    def input_mode(self) -> str:
        return "filepath"

    def _load_model_impl(self, provider) -> None:
        print(f"Loading Qwen2.5-Omni model: {provider.model_id}")

        self.device = provider.resolved_device()

        # Qwen2.5-Omni uses device_map="auto" for multi-GPU shard support.
        # Inject before provider.load() so the provider builds it correctly.
        if self.device == "cuda":
            provider.extra_model_kwargs.setdefault("device_map", "auto")

        self.model, self.processor = provider.load(
            model_cls=Qwen2_5OmniForConditionalGeneration,
            processor_cls=Qwen2_5OmniProcessor,
        )
        print(f"Model loaded on: {self.device}")

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> List[str]:
        from qwen_omni_utils import process_mm_info

        conversations = []
        for file_path in file_paths:
            conversations.append([
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": file_path},
                        {"type": "text", "text": "Please transcribe this audio, only return transcription - no additional text."},
                    ],
                }
            ])

        text_prompts = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )

        audios, images, videos = process_mm_info(conversations, use_audio_in_video=False)

        inputs = self.processor(
            text=text_prompts,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False
        )

        inputs = inputs.to(self.model.device).to(self.model.dtype)

        import torch
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, return_audio=False
            )

        # Qwen2.5-Omni generate() returns (text_ids, audio_ids) tuple, but with return_audio=False it might just be text_ids
        text_ids = outputs[0] if isinstance(outputs, tuple) else outputs
        text_ids = text_ids[:, inputs["input_ids"].shape[1]:]
        responses = self.processor.batch_decode(text_ids, skip_special_tokens=True)

        transcriptions = [resp.strip() if resp else "" for resp in responses]

        del inputs, text_ids, outputs
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return transcriptions
