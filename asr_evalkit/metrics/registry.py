"""Registry for ASR metrics."""

from typing import Type, Dict, Callable

from asr_evalkit.metrics.base import BaseMetric


class MetricRegistry:
    """Registry for ASR evaluation metrics.
    
    Provides a centralized registry for discovering and instantiating
    metrics by name.
    
    Example:
        ```python
        # Register a metric using decorator
        @MetricRegistry.register("wer")
        class WERMetric(BaseMetric):
            ...
        
        # Get and instantiate a metric
        metric = MetricRegistry.create("wer")
        score = metric.compute(predictions, references)
        
        # List all registered metrics
        print(MetricRegistry.list_all())  # ['wer', 'cer']
        ```
    """
    
    _metrics: Dict[str, Type[BaseMetric]] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseMetric]], Type[BaseMetric]]:
        """Decorator to register a metric.
        
        Args:
            name: Unique name for the metric
            
        Returns:
            Decorator function
        """
        def decorator(metric_cls: Type[BaseMetric]) -> Type[BaseMetric]:
            if name in cls._metrics:
                raise ValueError(f"Metric '{name}' is already registered")
            
            if not issubclass(metric_cls, BaseMetric):
                raise TypeError(
                    f"Metric must be a subclass of BaseMetric, "
                    f"got {metric_cls.__name__}"
                )
            
            cls._metrics[name] = metric_cls
            return metric_cls
        
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[BaseMetric]:
        """Get a metric class by name.
        
        Args:
            name: Name of the registered metric
            
        Returns:
            The metric class
            
        Raises:
            KeyError: If metric is not registered
        """
        if name not in cls._metrics:
            available = ", ".join(cls._metrics.keys()) if cls._metrics else "none"
            raise KeyError(
                f"Metric '{name}' not found. Available metrics: {available}"
            )
        
        return cls._metrics[name]
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseMetric:
        """Create a metric instance by name.
        
        Args:
            name: Name of the registered metric
            **kwargs: Arguments to pass to the metric constructor
            
        Returns:
            An instance of the metric
        """
        metric_cls = cls.get(name)
        return metric_cls(**kwargs)
    
    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered metric names.
        
        Returns:
            List of registered metric names
        """
        return list(cls._metrics.keys())
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered metrics. Useful for testing."""
        cls._metrics.clear()
