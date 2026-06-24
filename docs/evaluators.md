# Evaluators

An `Evaluator` runs the inference logic. It interacts with the model provided by the hardware `Provider` to generate transcribed text from raw audio arrays or files.

## Adding a Custom Evaluator

To add a new ASR model architecture, subclass `BaseEvaluator` in `asr_evalkit/evaluators/models/`.

### 1. Define the Evaluator
You must implement `_load_model_impl`, and either `transcribe_batch_arrays` (for array inputs) or `transcribe_batch_files` (for filepath inputs).

```python
from typing import Dict, Any, List
import numpy as np

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.providers import HuggingFaceProvider
from asr_evalkit.evaluators.registry import EvaluatorRegistry

@EvaluatorRegistry.register("custom_asr")
class CustomASREvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "Custom ASR Model"
        
    @property
    def description(self) -> str:
        return "Evaluates my bespoke ASR architecture."
    
    @property
    def supported_providers(self) -> tuple[type, ...]:
        # Restrict this evaluator to HF providers only
        return (HuggingFaceProvider,)

    @property
    def input_mode(self) -> str:
        # Does the model expect raw waveforms ("array") or file paths ("filepath")?
        return "array"

    def _load_model_impl(self, provider: HuggingFaceProvider) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        
        # 1. Defer to the provider to get weights
        self.model, self.processor = provider.load(
            model_cls=AutoModelForSpeechSeq2Seq, 
            processor_cls=AutoProcessor
        )
        
        # 2. Extract hardware properties
        self.device = provider.resolved_device()
        self.dtype = provider.resolved_dtype()

    def transcribe(self, sample: "ASRSample", language: str = None, **kwargs) -> str:
        # Only needed if overriding the default batching approach
        return super().transcribe(sample, language=language, **kwargs)

    def transcribe_batch_arrays(self, audio_batch: List[dict], language: str = None, **kwargs) -> List[str]:
        # Run inference efficiently for a batch
        # Extract audio arrays and single sample rate
        arrays = [item["array"] for item in audio_batch]
        sample_rate = audio_batch[0]["sampling_rate"]
        
        inputs = self.processor(arrays, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device, dtype=self.dtype)
        
        outputs = self.model.generate(**inputs)
        return self.processor.batch_decode(outputs, skip_special_tokens=True)
```

### 2. Register Your Evaluator
The `@EvaluatorRegistry.register("custom_asr")` decorator handles auto-discovery. Next time you run `asr-evalkit --list-evaluators`, your model will appear, and it can be invoked via `asr-evalkit --evaluator custom_asr`.

---

## Real-World Examples

For reference, here are the existing evaluators in the codebase:

| Evaluator | File | Provider | Input Mode | Notes |
|---|---|---|---|---|
| `whisper` | `whisper.py` | `HuggingFaceProvider` | `array` | OpenAI Whisper via Transformers |
| `meralion` | `meralion.py` | `HuggingFaceProvider` | `array` | MERaLiON multilingual |
| `qwen3_asr` | `qwen3_asr.py` | `VLLMProvider` | `filepath` | Qwen3-ASR via qwen-asr SDK |
| `qwen_omni` | `qwen_omni.py` | `HuggingFaceProvider` | `filepath` | Qwen2.5-Omni multimodal |
| `seallm_audio` | `seallm_audio.py` | `VLLMProvider` | `array` | SeaLLMs-Audio-7B via vLLM |
| `phi4` | `phi4.py` | `HuggingFaceProvider` | `array` | Phi-4-multimodal with peft patch |
| `parakeet` | `parakeet.py` | `NeMoProvider` | `filepath` | NVIDIA Parakeet (FastConformer) |
| `canary` | `canary.py` | `NeMoProvider` | `filepath` | NVIDIA Canary |
| **`nemotron_asr`** | **`nemotron_asr.py`** | **`NeMoProvider`** | **`filepath`** | **NVIDIA Nemotron 3.5 ASR — cache-aware streaming, 40-language prompt-conditioned** |

### Nemotron ASR specifics

The Nemotron evaluator (`nemotron_asr.py`) is a good example of handling a **prompt-conditioned streaming model** with NeMo. Key implementation details:

- **Language-ID prompt**: The evaluator maps BCP-47 language codes (e.g. `"en"`, `"ja"`) to Nemotron locale codes (e.g. `"en-US"`, `"ja-JP"`) and passes them via `target_lang`. Unknown languages fall back to `"auto"` for automatic detection.
- **Language tag stripping**: In auto-detect mode, the model appends language tags (e.g. `<en-US>`) to transcripts. These are stripped before scoring.
- **Prompt mode injection**: The model's lhotse dataloader requires per-cut language labels, but the `transcribe()` pipeline strips manifest metadata during reprocessing. The evaluator monkey-patches `_setup_transcribe_dataloader` to set `default_prompt_mode = "auto"` on the dataset, allowing transcription without per-sample language annotations.
- **No inter-batch cache flush**: Unlike other evaluators, `transcribe_batch_files` does not call `torch.cuda.empty_cache()` between batches because the streaming model's internal encoder caches depend on persistent GPU memory.
