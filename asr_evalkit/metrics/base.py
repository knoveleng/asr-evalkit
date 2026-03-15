"""Base class for ASR metrics."""

from abc import ABC, abstractmethod
from typing import List


class BaseMetric(ABC):
    """Abstract base class for ASR evaluation metrics.
    
    All metrics must inherit from this class and implement
    the required abstract methods.
    
    Example:
        ```python
        @MetricRegistry.register("custom_metric")
        class CustomMetric(BaseMetric):
            @property
            def name(self) -> str:
                return "custom_metric"
            
            def compute(self, predictions, references) -> float:
                # Custom metric computation
                return score
        ```
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this metric.
        
        Returns:
            str: Metric name (e.g., "wer", "cer")
        """
        pass
    
    @property
    def description(self) -> str:
        """Human-readable description of the metric.
        
        Returns:
            str: Description of what this metric measures.
        """
        return f"{self.name} metric"
    
    @abstractmethod
    def compute(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute the metric value.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            float: Metric value (typically 0.0 to 1.0, but can be higher for error rates)
        """
        pass
    
    def compute_single(self, prediction: str, reference: str) -> float:
        """Compute metric for a single prediction-reference pair.
        
        Args:
            prediction: Single predicted transcription
            reference: Single reference transcription
            
        Returns:
            float: Metric value
        """
        return self.compute([prediction], [reference])
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
