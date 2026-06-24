"""Model evaluator implementations.

Imports all model evaluators to ensure they are registered.
"""

from asr_evalkit.evaluators.models.whisper import WhisperEvaluator
from asr_evalkit.evaluators.models.meralion import MERaLiONEvaluator
from asr_evalkit.evaluators.models.qwen3_asr import Qwen3ASREvaluator
from asr_evalkit.evaluators.models.qwen_omni import QwenOmniEvaluator
from asr_evalkit.evaluators.models.seallm_audio import SeaLLMAudioEvaluator
from asr_evalkit.evaluators.models.phi4 import Phi4Evaluator
from asr_evalkit.evaluators.models.parakeet import ParakeetEvaluator
from asr_evalkit.evaluators.models.canary import CanaryEvaluator
from asr_evalkit.evaluators.models.nemotron_asr import NemotronASREvaluator

__all__ = [
    "WhisperEvaluator",
    "MERaLiONEvaluator",
    "Qwen3ASREvaluator",
    "QwenOmniEvaluator",
    "SeaLLMAudioEvaluator",
    "Phi4Evaluator",
    "ParakeetEvaluator",
    "CanaryEvaluator",
    "NemotronASREvaluator",
]
