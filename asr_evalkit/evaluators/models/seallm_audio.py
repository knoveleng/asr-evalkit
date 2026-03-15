"""SeaLLM-Audio model evaluator.

SeaLLMs-Audio-7B uses vLLM for inference (recommended by the model authors).
Audio is loaded as float32 arrays at 16 kHz and passed directly to the
vLLM multi-modal input API.

References:
  https://huggingface.co/SeaLLMs/SeaLLMs-Audio-7B
"""

from typing import List, Optional

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry
from transformers import AutoProcessor


@EvaluatorRegistry.register("seallm_audio")
class SeaLLMAudioEvaluator(BaseEvaluator):
    """Evaluator for SeaLLM-Audio Southeast Asian ASR models."""

    TARGET_SAMPLE_RATE = 16000

    @property
    def name(self) -> str:
        return "seallm_audio"

    @property
    def description(self) -> str:
        return "SeaLLM-Audio Southeast Asian ASR evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import VLLMProvider
        return (VLLMProvider,)

    @property
    def input_mode(self) -> str:
        return "array"

    def _load_model_impl(self, provider) -> None:
        print(f"Loading SeaLLM-Audio model: {provider.model_id}")

        self.processor = AutoProcessor.from_pretrained(
            provider.model_id,
            revision=getattr(provider, "revision", "main"),
            trust_remote_code=True,
        )

        provider.extra_llm_kwargs.setdefault("trust_remote_code", True)
        provider.extra_llm_kwargs.setdefault("enforce_eager", True)
        provider.extra_llm_kwargs.setdefault("limit_mm_per_prompt", {"audio": 5})

        self.model, _ = provider.load()
        self.device = provider.resolved_device()
        print("SeaLLM-Audio loaded via vllm")

    def transcribe_batch_arrays(
        self,
        audio_batch: List[dict],
        language: Optional[str] = None,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> List[str]:
        from vllm import SamplingParams

        prompt = "Please transcribe this speech."
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": None},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )

        sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=max_new_tokens,
            repetition_penalty=1.1,
            top_p=0.9,
            top_k=20,
            stop_token_ids=[],
        )

        inputs = []
        for audio_dict in audio_batch:
            array = self._prepare_audio(audio_dict)
            inputs.append({
                "prompt": text,
                "multi_modal_data": {
                    "audio": [(array, self.TARGET_SAMPLE_RATE)]
                },
            })

        outputs = self.model.generate(inputs, sampling_params)
        return [out.outputs[0].text.strip() for out in outputs]
