"""Character Error Rate (CER) metric implementation."""

from typing import List


from asr_evalkit.metrics.base import BaseMetric
from asr_evalkit.metrics.registry import MetricRegistry


@MetricRegistry.register("cer")
class CERMetric(BaseMetric):
    """Character Error Rate metric.
    
    CER is computed similar to WER but at the character level:
        CER = (S + D + I) / N
    
    Where:
        S = number of character substitutions
        D = number of character deletions
        I = number of character insertions
        N = number of characters in reference
    
    Example:
        ```python
        metric = CERMetric()
        cer = metric.compute(
            predictions=["hello"],
            references=["hallo"]
        )
        print(f"CER: {cer:.2%}")  # CER: 20.00%
        ```
    """
    
    @property
    def name(self) -> str:
        return "cer"
    
    @property
    def description(self) -> str:
        return "Character Error Rate - measures character-level transcription errors"
    
    def compute(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute Character Error Rate.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            float: CER value (0.0 = perfect, 1.0 = 100% error rate)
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
        return jiwer.cer(references, predictions) * 100     # Scale to percentage
