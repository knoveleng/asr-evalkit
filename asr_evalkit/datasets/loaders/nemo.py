"""NeMo manifest dataset loader — yields filepath samples.

NeMo evaluators (Parakeet, Canary) work natively with file paths.
This loader returns :class:`~asr_evalkit.datasets.base.ASRSample` objects
whose ``audio`` field is a **filepath dict** ``{"filepath": str}``, so
the evaluator can pass the path directly to NeMo — **no audio loading**.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Optional

from asr_evalkit.datasets.base import BaseDataset, ASRSample
from asr_evalkit.datasets.registry import DatasetRegistry


@DatasetRegistry.register("nemo")
class NeMoDataset(BaseDataset):
    """Dataset loader for NeMo JSON-lines manifest files.

    NeMo manifests have lines like::

        {"audio_filepath": "/data/audio.wav", "text": "hello world", "duration": 3.1}

    This loader yields :class:`~asr_evalkit.datasets.base.ASRSample` with
    ``audio = {"filepath": str}`` — the file is **never read into memory**
    by the dataset itself.

    The dataset can be instantiated and loaded in one step:

    .. code-block:: python

        dataset = NeMoDataset(
            "data/nemo_samples/manifest.jsonl",
            max_samples=5,
        )
        results = runner.run(dataset=dataset, normalizer=normalizer)

    """

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        base_path: Optional[str] = None,
        audio_column: str = "audio_filepath",
        text_column: str = "text",
        duration_key: str = "duration",
        min_duration: Optional[float] = None,
        max_duration: Optional[float] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        path:
            Path to the JSON-lines manifest file.  If provided, the manifest
            is loaded automatically on construction.
        base_path:
            Base directory prepended to relative audio paths.
        audio_column:
            Manifest key for the audio file path.
        text_column:
            Manifest key for the reference transcription.
        duration_key:
            Manifest key for audio duration (used for filtering only).
        min_duration / max_duration:
            Optional duration filters in seconds.
        max_samples:
            Cap on how many samples to yield. Stored on the object and used
            by :meth:`iterate_samples` when no explicit override is given.
        """
        self.base_path = Path(base_path) if base_path else None
        self.audio_column = audio_column
        self.text_column = text_column
        self.duration_key = duration_key
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.max_samples = max_samples
        self._samples: list[dict] = []

        # Auto-load when path is given at construction time
        if path is not None:
            self.load(path)

    @property
    def name(self) -> str:
        return "nemo"

    @property
    def description(self) -> str:
        return "NeMo JSON-lines manifest loader"

    def load(self, path: str, **kwargs) -> None:
        """Load a NeMo manifest file.

        Parameters
        ----------
        path:
            Path to the JSON-lines manifest file.
        """
        manifest_path = Path(path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        print(f"\nLoading dataset: {path}")
        self._samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Duration filtering
                duration = entry.get(self.duration_key)
                if duration is not None:
                    if self.min_duration and duration < self.min_duration:
                        continue
                    if self.max_duration and duration > self.max_duration:
                        continue

                self._samples.append(entry)

    def iterate_samples(
        self,
        max_samples: Optional[int] = None,
    ) -> Iterator[ASRSample]:
        """Yield :class:`ASRSample` with filepath-based audio.

        Parameters
        ----------
        max_samples:
            Override for this call only.  When ``None`` uses
            ``self.max_samples`` (set at construction time).
        """
        limit = max_samples if max_samples is not None else self.max_samples
        count = 0
        for entry in self._samples:
            if limit is not None and count >= limit:
                break

            audio_path = entry[self.audio_column]
            if self.base_path and not Path(audio_path).is_absolute():
                audio_path = str(self.base_path / audio_path)
            else:
                audio_path = str(audio_path)

            yield ASRSample(
                audio={"filepath": audio_path},
                text=entry.get(self.text_column, ""),
            )
            count += 1

    def __len__(self) -> int:
        return len(self._samples)
