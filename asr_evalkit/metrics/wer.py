"""Word Error Rate (WER) metric implementation."""

from typing import List


from asr_evalkit.metrics.base import BaseMetric
from asr_evalkit.metrics.registry import MetricRegistry


@MetricRegistry.register("wer")
class WERMetric(BaseMetric):
    """Word Error Rate metric.
    
    WER is computed as:
        WER = (S + D + I) / N
    
    Where:
        S = number of substitutions
        D = number of deletions
        I = number of insertions
        N = number of words in reference
    
    Example:
        ```python
        metric = WERMetric()
        wer = metric.compute(
            predictions=["hello world"],
            references=["hello there world"]
        )
        print(f"WER: {wer:.2%}")  # WER: 33.33%
        ```
    """
    
    @property
    def name(self) -> str:
        return "wer"
    
    @property
    def description(self) -> str:
        return "Word Error Rate - measures word-level transcription errors"
    
    def compute(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute Word Error Rate.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            float: WER value (0.0 = perfect, 1.0 = 100% error rate)
        """
        if len(predictions) != len(references):
            raise ValueError(
                f"Number of predictions ({len(predictions)}) must match "
                f"number of references ({len(references)})"
            )
        
        if len(predictions) == 0:
            return 0.0
        
        # Handle empty strings
        predictions = [p if p else "" for p in predictions]
        references = [r if r else "" for r in references]
        
        import jiwer
        return jiwer.wer(references, predictions) * 100     # Scale to percentage
