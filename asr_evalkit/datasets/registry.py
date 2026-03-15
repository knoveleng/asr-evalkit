"""Registry for dataset loaders."""

from typing import Type, Dict, Callable

from asr_evalkit.datasets.base import BaseDataset


class DatasetRegistry:
    """Registry for ASR dataset loaders.
    
    Provides a centralized registry for discovering and instantiating
    dataset loaders by name.
    
    Example:
        ```python
        # Register a dataset loader using decorator
        @DatasetRegistry.register("huggingface")
        class HuggingFaceDataset(BaseDataset):
            ...
        
        # Create and use a dataset loader
        dataset = DatasetRegistry.create("huggingface")
        dataset.load("mozilla-foundation/common_voice_11_0", split="test")
        
        for sample in dataset.iterate(max_samples=100):
            audio = dataset.get_audio(sample)
            text = dataset.get_text(sample)
        ```
    """
    
    _datasets: Dict[str, Type[BaseDataset]] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseDataset]], Type[BaseDataset]]:
        """Decorator to register a dataset loader.
        
        Args:
            name: Unique name for the dataset loader
            
        Returns:
            Decorator function
        """
        def decorator(dataset_cls: Type[BaseDataset]) -> Type[BaseDataset]:
            if name in cls._datasets:
                raise ValueError(f"Dataset '{name}' is already registered")
            
            if not issubclass(dataset_cls, BaseDataset):
                raise TypeError(
                    f"Dataset must be a subclass of BaseDataset, "
                    f"got {dataset_cls.__name__}"
                )
            
            cls._datasets[name] = dataset_cls
            return dataset_cls
        
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[BaseDataset]:
        """Get a dataset loader class by name.
        
        Args:
            name: Name of the registered dataset loader
            
        Returns:
            The dataset loader class
            
        Raises:
            KeyError: If dataset loader is not registered
        """
        if name not in cls._datasets:
            available = ", ".join(cls._datasets.keys()) if cls._datasets else "none"
            raise KeyError(
                f"Dataset '{name}' not found. Available datasets: {available}"
            )
        
        return cls._datasets[name]
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseDataset:
        """Create a dataset loader instance by name.
        
        Args:
            name: Name of the registered dataset loader
            **kwargs: Arguments to pass to the dataset constructor
            
        Returns:
            An instance of the dataset loader
        """
        dataset_cls = cls.get(name)
        return dataset_cls(**kwargs)
    
    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered dataset loader names.
        
        Returns:
            List of registered dataset loader names
        """
        return list(cls._datasets.keys())
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered datasets. Useful for testing."""
        cls._datasets.clear()
