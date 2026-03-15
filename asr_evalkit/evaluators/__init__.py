"""ASR Model Evaluators Module.

Provides abstract base class, registry, and implementations for ASR model evaluation.

Example:
    ```python
    from asr_evalkit.evaluators import EvaluatorRegistry, BaseEvaluator
    
    # List available evaluators
    print(EvaluatorRegistry.list_all())
    
    # Create an evaluator
    evaluator = EvaluatorRegistry.create("whisper")
    evaluator.load_model("openai/whisper-large-v3", device="cuda")
    
    # Transcribe
    result = evaluator.transcribe(audio_dict)
    ```
"""

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry

# Import model implementations to register them
from asr_evalkit.evaluators.models import (
    WhisperEvaluator,
    MERaLiONEvaluator,
    Qwen3ASREvaluator,
    QwenOmniEvaluator,
    SeaLLMAudioEvaluator,
    Phi4Evaluator,
    ParakeetEvaluator,
    CanaryEvaluator,
)

__all__ = [
    "BaseEvaluator",
    "EvaluatorRegistry",
    "WhisperEvaluator",
    "MERaLiONEvaluator",
    "Qwen3ASREvaluator",
    "QwenOmniEvaluator",
    "SeaLLMAudioEvaluator",
    "Phi4Evaluator",
    "ParakeetEvaluator",
    "CanaryEvaluator",
]
