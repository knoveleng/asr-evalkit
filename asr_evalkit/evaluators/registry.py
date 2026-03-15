"""Registry for model evaluators."""

from typing import Type, Dict, Callable

from asr_evalkit.evaluators.base import BaseEvaluator


class EvaluatorRegistry:
    """Registry for ASR model evaluators.
    
    Provides a centralized registry for discovering and instantiating
    model evaluators by name.
    
    Example:
        ```python
        # Register an evaluator using decorator
        @EvaluatorRegistry.register("whisper")
        class WhisperEvaluator(BaseEvaluator):
            ...
        
        # Get and instantiate an evaluator
        evaluator = EvaluatorRegistry.create("whisper")
        evaluator.load_model("openai/whisper-large-v3", device="cuda")
        
        # List all registered evaluators
        print(EvaluatorRegistry.list_all())
        ```
    """
    
    _evaluators: Dict[str, Type[BaseEvaluator]] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseEvaluator]], Type[BaseEvaluator]]:
        """Decorator to register a model evaluator.
        
        Args:
            name: Unique name for the evaluator
            
        Returns:
            Decorator function
        """
        def decorator(evaluator_cls: Type[BaseEvaluator]) -> Type[BaseEvaluator]:
            if name in cls._evaluators:
                raise ValueError(f"Evaluator '{name}' is already registered")
            
            if not issubclass(evaluator_cls, BaseEvaluator):
                raise TypeError(
                    f"Evaluator must be a subclass of BaseEvaluator, "
                    f"got {evaluator_cls.__name__}"
                )
            
            cls._evaluators[name] = evaluator_cls
            return evaluator_cls
        
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[BaseEvaluator]:
        """Get an evaluator class by name.
        
        Args:
            name: Name of the registered evaluator
            
        Returns:
            The evaluator class
            
        Raises:
            KeyError: If evaluator is not registered
        """
        if name not in cls._evaluators:
            available = ", ".join(cls._evaluators.keys()) if cls._evaluators else "none"
            raise KeyError(
                f"Evaluator '{name}' not found. Available evaluators: {available}"
            )
        
        return cls._evaluators[name]
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseEvaluator:
        """Create an evaluator instance by name.
        
        Args:
            name: Name of the registered evaluator
            **kwargs: Arguments to pass to the evaluator constructor
            
        Returns:
            An instance of the evaluator
        """
        evaluator_cls = cls.get(name)
        return evaluator_cls(**kwargs)
    
    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered evaluator names.
        
        Returns:
            List of registered evaluator names
        """
        return list(cls._evaluators.keys())
    
    @classmethod
    def get_info(cls, name: str) -> dict:
        """Get information about a registered evaluator.
        
        Args:
            name: Name of the registered evaluator
            
        Returns:
            Dictionary with evaluator information
        """
        evaluator_cls = cls.get(name)
        
        try:
            temp_instance = evaluator_cls.__new__(evaluator_cls)
            description = temp_instance.description if hasattr(temp_instance, 'description') else ""
        except Exception:
            description = evaluator_cls.__doc__ or ""
        
        return {
            "name": name,
            "class": evaluator_cls.__name__,
            "module": evaluator_cls.__module__,
            "description": description
        }
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered evaluators. Useful for testing."""
        cls._evaluators.clear()
