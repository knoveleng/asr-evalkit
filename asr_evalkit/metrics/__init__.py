"""ASR Metrics Module.

Provides abstract base class and implementations for ASR evaluation metrics.

Example:
    ```python
    from asr_evalkit.metrics import MetricRegistry, WERMetric, CERMetric
    
    # Using registry
    wer_metric = MetricRegistry.create("wer")
    wer = wer_metric.compute(predictions, references)
    
    # Direct instantiation
    cer_metric = CERMetric()
    cer = cer_metric.compute(predictions, references)
    ```
"""

from asr_evalkit.metrics.base import BaseMetric
from asr_evalkit.metrics.registry import MetricRegistry

# Import implementations to register them
from asr_evalkit.metrics.wer import WERMetric
from asr_evalkit.metrics.cer import CERMetric

__all__ = [
    "BaseMetric",
    "MetricRegistry",
    "WERMetric",
    "CERMetric",
]
