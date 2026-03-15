"""Microsoft Phi-4 multimodal evaluator.

Phi-4-multimodal-instruct uses remote model code (modeling_phi4mm.py) that
calls `peft.get_peft_model()` on `Phi4MMModel` during `__init__`. As of
peft >= 0.13, `PeftModelForCausalLM.__init__` unconditionally accesses
`self.base_model.prepare_inputs_for_generation` — but `Phi4MMModel` is a
pure encoder backbone and does not define this method, causing:

    AttributeError: 'Phi4MMModel' object has no attribute 'prepare_inputs_for_generation'

Fix: patch `PeftModelForCausalLM.__init__` to inject the missing method on
the model before the parent init runs. peft is already imported at this
point so the patch takes effect immediately, before any `from_pretrained`.
"""

import sys
from typing import List, Optional

import torch

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry


# ---------------------------------------------------------------------------
# peft compatibility shim — applied once at module-import time
# ---------------------------------------------------------------------------

def _patch_peft_causal_lm() -> None:
    """Patch PeftModelForCausalLM.__init__ to handle models that lack
    prepare_inputs_for_generation (e.g. Phi4MMModel backbone).

    Idempotent — subsequent calls are no-ops.
    """
    try:
        from peft import peft_model as peft_model_mod
        cls = peft_model_mod.PeftModelForCausalLM
    except Exception:
        return

    if getattr(cls, "_phi4_patched", False):
        return

    _original_init = cls.__init__

    def _patched_init(self, model, peft_config, adapter_name="default", *args, **kwargs):
        # peft line 1685 does:
        #   self.base_model_prepare_inputs_for_generation =
        #       self.base_model.prepare_inputs_for_generation
        # The base model here is the raw nn.Module passed to get_peft_model.
        # If it lacks the attribute, inject a no-op stub so peft can attach.
        if not hasattr(model, "prepare_inputs_for_generation"):
            def _stub(input_ids, **kw):
                return {"input_ids": input_ids, **kw}
            model.prepare_inputs_for_generation = _stub

        _original_init(self, model, peft_config, adapter_name, *args, **kwargs)

    cls.__init__ = _patched_init
    cls._phi4_patched = True


# Apply the patch at import time so it's ready before any from_pretrained call.
_patch_peft_causal_lm()


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

@EvaluatorRegistry.register("phi4")
class Phi4Evaluator(BaseEvaluator):
    """Evaluator for Microsoft Phi-4 multimodal models."""

    TARGET_SAMPLE_RATE = 16000

    @property
    def name(self) -> str:
        return "phi4"

    @property
    def description(self) -> str:
        return "Microsoft Phi-4 multimodal ASR evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        from asr_evalkit.evaluators.providers import HuggingFaceProvider
        return (HuggingFaceProvider,)

    @property
    def input_mode(self) -> str:
        return "array"

    def _load_model_impl(self, provider) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        print(f"Loading Phi-4 model: {provider.model_id}")
        attn = "flash_attention_2" if getattr(provider, "use_flash_attention", False) else "eager"
        provider.extra_model_kwargs.setdefault("_attn_implementation", attn)

        self.model, self.processor = provider.load(
            model_cls=AutoModelForCausalLM,
            processor_cls=AutoProcessor,
        )
        self.device = provider.resolved_device()
        print(f"Phi-4 model loaded on: {self.device}")

    def transcribe_batch_arrays(
        self,
        audio_batch: List[dict],
        language: Optional[str] = None,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> List[str]:
        prompt = "Transcribe the audio to text."
        conversation = [[{"role": "user", "content": f"<|audio_1|>\n{prompt}"}]]
        chat_prompt = self.processor.tokenizer.apply_chat_template(
            conversation=conversation, tokenize=False, add_generation_prompt=True
        )

        transcriptions = []
        for audio in audio_batch:
            array = self._prepare_audio(audio)
            inputs = self.processor(
                text=chat_prompt,
                audios=[(array, self.TARGET_SAMPLE_RATE)],
                return_tensors="pt",
            )
            inputs = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                    use_cache=False,
                    num_logits_to_keep=1,
                )

            response = self.processor.batch_decode(
                outputs[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            transcriptions.append(response[0].strip() if response else "")

            del inputs, outputs
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return transcriptions
