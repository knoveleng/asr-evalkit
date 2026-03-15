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
