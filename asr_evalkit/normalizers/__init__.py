"""ASR Text Normalizers Module.

Provides abstract base class and implementations for text normalization.

Example:
    ```python
    from asr_evalkit.normalizers import (
        NormalizerRegistry,
        TextNormalizer,
        MultilingualNormalizer
    )
    
    # Using registry
    normalizer = NormalizerRegistry.create("text", lowercase=True)
    normalized = normalizer.normalize("Hello, World!")
    
    # Direct instantiation
    multi_norm = MultilingualNormalizer()
    normalized_zh = multi_norm.normalize("你好世界!", language="zh")
    ```
"""

from asr_evalkit.normalizers.base import BaseNormalizer
from asr_evalkit.normalizers.registry import NormalizerRegistry

# Import implementations to register them
from asr_evalkit.normalizers.normalizer import (
    TextNormalizer,
)

__all__ = [
    "BaseNormalizer",
    "NormalizerRegistry",
    "TextNormalizer",
    "MultilingualNormalizer",
]
