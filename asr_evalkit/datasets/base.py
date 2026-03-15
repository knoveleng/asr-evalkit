"""Base class for ASR datasets.

Defines the canonical :class:`ASRSample` type and the :class:`BaseDataset`
interface that all dataset loaders must implement.

The key design principle:

* :class:`~asr_evalkit.datasets.loaders.huggingface.HuggingFaceDataset`
  yields **array samples** — ``audio`` is ``{"array": np.ndarray, "sampling_rate": int}``.
* :class:`~asr_evalkit.datasets.loaders.nemo.NeMoDataset`
  yields **filepath samples** — ``audio`` is ``{"filepath": str}``.

This means evaluators receive the right input type directly from the dataset,
with **no temp-file creation** in either direction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional


# ---------------------------------------------------------------------------
# Canonical sample type
# ---------------------------------------------------------------------------


@dataclass
class ASRSample:
    """One evaluation sample returned by :meth:`BaseDataset.iterate_samples`.

    Attributes
    ----------
    audio:
        Either an **array dict** ``{"array": np.ndarray, "sampling_rate": int}``
        (produced by HuggingFace loaders) or a **filepath dict**
        ``{"filepath": str}`` (produced by NeMo loaders).
    text:
        Ground-truth reference transcription.
    """

    audio: dict  # {"array": ..., "sampling_rate": ...} OR {"filepath": str}
    text: str


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseDataset(ABC):
    """Abstract base class for ASR dataset loaders.

    Subclasses implement :meth:`load` and :meth:`iterate_samples`.
    The :meth:`iterate_samples` method must yield :class:`ASRSample`
    objects so that the evaluator can consume them without knowing the
    underlying storage format.

    Example::

        @DatasetRegistry.register("custom")
        class CustomDataset(BaseDataset):
            @property
            def name(self) -> str:
                return "custom"

            def load(self, path, **kwargs):
                self._data = load_custom_data(path)

            def iterate_samples(self, max_samples=None):
                for i, item in enumerate(self._data):
                    if max_samples and i >= max_samples:
                        break
                    yield ASRSample(
                        audio={"array": item["audio"], "sampling_rate": 16000},
                        text=item["transcription"],
                    )
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this dataset loader."""
        pass

    @property
    def description(self) -> str:
        return f"{self.name} dataset loader"

    @abstractmethod
    def load(self, path: str, **kwargs) -> None:
        """Load the dataset.

        Parameters
        ----------
        path:
            Path or identifier for the dataset.
        **kwargs:
            Additional loader-specific arguments.
        """
        pass

    @abstractmethod
    def iterate_samples(
        self,
        max_samples: Optional[int] = None,
    ) -> Iterator[ASRSample]:
        """Iterate over samples as :class:`ASRSample` objects.

        Parameters
        ----------
        max_samples:
            Cap on the number of samples to yield (``None`` = all).

        Yields
        ------
        ASRSample
            Each sample with its canonical audio representation and text.
        """
        pass

    def __len__(self) -> int:
        """Return dataset size, or -1 if unknown (e.g. streaming)."""
        return -1

    def __iter__(self) -> Iterator[ASRSample]:
        """Convenience: iterate using ``for sample in dataset``."""
        return self.iterate_samples()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
