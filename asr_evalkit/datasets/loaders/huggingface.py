"""HuggingFace dataset loader — yields array samples."""

from __future__ import annotations

from typing import Iterator, Optional

from asr_evalkit.datasets.base import BaseDataset, ASRSample
from asr_evalkit.datasets.registry import DatasetRegistry


@DatasetRegistry.register("huggingface")
class HuggingFaceDataset(BaseDataset):
    """Dataset loader for HuggingFace datasets.

    Yields :class:`~asr_evalkit.datasets.base.ASRSample` objects whose
    ``audio`` field is an **array dict**
    ``{"array": np.ndarray, "sampling_rate": int}``.

    The dataset can be instantiated with all parameters up-front and then
    iterated directly — no separate ``load()`` call required in that case:

    Example (direct instantiation):

    .. code-block:: python

        dataset = HuggingFaceDataset(
            "openslr/librispeech_asr",
            config="clean",
            split="test",
            max_samples=100,
        )
        results = runner.run(dataset=dataset, normalizer=normalizer)

    Example (manual load):

    .. code-block:: python

        dataset = HuggingFaceDataset(audio_column="audio", text_column="text")
        dataset.load("openslr/librispeech_asr", split="test", config="clean")
    """

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        config: Optional[str] = None,
        split: Optional[str] = "test",
        audio_column: str = "audio",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        streaming: bool = True,
        trust_remote_code: bool = True,
    ):
        """
        Parameters
        ----------
        path:
            HuggingFace dataset id (e.g. ``"openslr/librispeech_asr"``).
            If provided, the dataset is loaded automatically on construction.
        config:
            Dataset configuration / subset name.
        split:
            Dataset split (``"test"``, ``"train"`` …).
        audio_column:
            Column name for audio data in the dataset.
        text_column:
            Column name for reference transcriptions.
        max_samples:
            Cap on how many samples to yield. Stored on the object and used
            by :meth:`iterate_samples` when no explicit override is given.
        streaming:
            Use streaming mode (memory-efficient for large datasets).
        trust_remote_code:
            Trust remote code for custom datasets.
        """
        self.audio_column = audio_column
        self.text_column = text_column
        self.max_samples = max_samples
        self._dataset = None
        self._streaming = False
        self._size = -1

        # Auto-load when path is given at construction time
        if path is not None:
            self.load(
                path,
                split=split,
                config=config,
                streaming=streaming,
                trust_remote_code=trust_remote_code,
            )

    @property
    def name(self) -> str:
        return "huggingface"

    @property
    def description(self) -> str:
        return "HuggingFace datasets loader with streaming support"

    def load(
        self,
        path: str,
        split: Optional[str] = "test",
        config: Optional[str] = None,
        streaming: bool = True,
        trust_remote_code: bool = True,
        **kwargs,
    ) -> None:
        """Load a HuggingFace dataset.

        Parameters
        ----------
        path:
            HuggingFace dataset id.
        split:
            Dataset split.
        config:
            Dataset configuration / subset name.
        streaming:
            Use streaming mode.
        trust_remote_code:
            Trust remote code for custom datasets.
        """
        from datasets import load_dataset

        self._streaming = streaming

        print(f"\nLoading dataset: {path}")
        load_kwargs: dict = {
            "path": path,
            "streaming": streaming,
            "trust_remote_code": trust_remote_code,
            **kwargs,
        }
        if split:
            load_kwargs["split"] = split
        if config:
            load_kwargs["name"] = config

        self._dataset = load_dataset(**load_kwargs)

        if not streaming and hasattr(self._dataset, "__len__"):
            self._size = len(self._dataset)

    def iterate_samples(
        self,
        max_samples: Optional[int] = None,
    ) -> Iterator[ASRSample]:
        """Yield :class:`ASRSample` with array-based audio.

        Parameters
        ----------
        max_samples:
            Override for this call only.  When ``None`` uses
            ``self.max_samples`` (set at construction time).
        """
        if self._dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() or pass path= to __init__.")

        limit = max_samples if max_samples is not None else self.max_samples
        count = 0
        for raw in self._dataset:
            if limit is not None and count >= limit:
                break

            audio_raw = raw[self.audio_column]
            text = str(raw[self.text_column])

            if isinstance(audio_raw, dict):
                audio = {
                    "array": audio_raw.get("array"),
                    "sampling_rate": audio_raw.get("sampling_rate", 16000),
                }
            else:
                audio = {"array": audio_raw, "sampling_rate": 16000}

            yield ASRSample(audio=audio, text=text)
            count += 1

    def __len__(self) -> int:
        return self._size
