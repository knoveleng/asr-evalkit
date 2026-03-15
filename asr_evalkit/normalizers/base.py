"""Base class for text normalizers."""

from abc import ABC, abstractmethod
from typing import List


class BaseNormalizer(ABC):
    """Abstract base class for text normalizers.
    
    All normalizers must inherit from this class and implement
    the required abstract methods.
    
    Example:
        ```python
        @NormalizerRegistry.register("custom")
        class CustomNormalizer(BaseNormalizer):
            @property
            def name(self) -> str:
                return "custom"
            
            def normalize(self, text: str) -> str:
                return text.lower().strip()
        ```
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this normalizer.
        
        Returns:
            str: Normalizer name (e.g., "text", "multilingual")
        """
        pass
    
    @property
    def description(self) -> str:
        """Human-readable description of the normalizer.
        
        Returns:
            str: Description of what this normalizer does.
        """
        return f"{self.name} text normalizer"
    
    @abstractmethod
    def normalize(self, text: str) -> str:
        """Normalize a single text string.
        
        Args:
            text: Input text to normalize
            
        Returns:
            str: Normalized text
        """
        pass
    
    def normalize_batch(self, texts: List[str]) -> List[str]:
        """Normalize a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of normalized texts
        """
        return [self.normalize(text) for text in texts]
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
    
    def __call__(self, text: str) -> str:
        """Allow normalizer to be called as a function.
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        return self.normalize(text)
