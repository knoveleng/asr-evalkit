"""Registry for text normalizers."""

from typing import Type, Dict, Callable

from asr_evalkit.normalizers.base import BaseNormalizer


class NormalizerRegistry:
    """Registry for text normalizers.
    
    Provides a centralized registry for discovering and instantiating
    normalizers by name.
    
    Example:
        ```python
        # Register a normalizer using decorator
        @NormalizerRegistry.register("text")
        class TextNormalizer(BaseNormalizer):
            ...
        
        # Create a normalizer
        normalizer = NormalizerRegistry.create("text", lowercase=True)
        normalized = normalizer.normalize("Hello World!")
        
        # List all registered normalizers
        print(NormalizerRegistry.list_all())
        ```
    """
    
    _normalizers: Dict[str, Type[BaseNormalizer]] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseNormalizer]], Type[BaseNormalizer]]:
        """Decorator to register a normalizer.
        
        Args:
            name: Unique name for the normalizer
            
        Returns:
            Decorator function
        """
        def decorator(normalizer_cls: Type[BaseNormalizer]) -> Type[BaseNormalizer]:
            if name in cls._normalizers:
                raise ValueError(f"Normalizer '{name}' is already registered")
            
            if not issubclass(normalizer_cls, BaseNormalizer):
                raise TypeError(
                    f"Normalizer must be a subclass of BaseNormalizer, "
                    f"got {normalizer_cls.__name__}"
                )
            
            cls._normalizers[name] = normalizer_cls
            return normalizer_cls
        
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[BaseNormalizer]:
        """Get a normalizer class by name.
        
        Args:
            name: Name of the registered normalizer
            
        Returns:
            The normalizer class
            
        Raises:
            KeyError: If normalizer is not registered
        """
        if name not in cls._normalizers:
            available = ", ".join(cls._normalizers.keys()) if cls._normalizers else "none"
            raise KeyError(
                f"Normalizer '{name}' not found. Available normalizers: {available}"
            )
        
        return cls._normalizers[name]
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseNormalizer:
        """Create a normalizer instance by name.
        
        Args:
            name: Name of the registered normalizer
            **kwargs: Arguments to pass to the normalizer constructor
            
        Returns:
            An instance of the normalizer
        """
        normalizer_cls = cls.get(name)
        return normalizer_cls(**kwargs)
    
    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered normalizer names.
        
        Returns:
            List of registered normalizer names
        """
        return list(cls._normalizers.keys())
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered normalizers. Useful for testing."""
        cls._normalizers.clear()
