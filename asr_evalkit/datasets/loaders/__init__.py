"""Dataset loader implementations.

Imports all dataset loader implementations to ensure they are registered.
"""

from asr_evalkit.datasets.loaders.huggingface import HuggingFaceDataset
from asr_evalkit.datasets.loaders.nemo import NeMoDataset

__all__ = ["HuggingFaceDataset", "NeMoDataset"]
