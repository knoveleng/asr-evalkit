"""Configuration dataclasses for ASR EvalKit.

Example::

    from asr_evalkit import Runner, ModelConfig, DatasetConfig, NormalizerConfig
    from asr_evalkit.evaluators.providers import HuggingFaceProvider

    provider = HuggingFaceProvider(
        model_id="openai/whisper-large-v3-turbo",
        device="cuda",
        use_fp16=True,
    )
    model = ModelConfig(evaluator="whisper", provider=provider)
    dataset = DatasetConfig.from_huggingface(
        path="openslr/librispeech_asr", config="clean", split="test", max_samples=5
    )
    normalizer = NormalizerConfig(normalize=True, remove_punctuation=True)

    runner = Runner(model=model)
    results = runner.run(dataset=dataset, normalizer=normalizer)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for the ASR model / evaluator.

    Pass a :class:`~asr_evalkit.evaluators.providers.HuggingFaceProvider`
    or :class:`~asr_evalkit.evaluators.providers.VLLMProvider` as the
    *provider* argument.  The provider holds **all** loading parameters
    (model_id, device, fp16, flash-attention …).

    Parameters
    ----------
    evaluator:
        Registered evaluator name (e.g. ``"whisper"``, ``"parakeet"``).
    provider:
        A fully-configured :class:`~asr_evalkit.evaluators.providers.HuggingFaceProvider`
        or :class:`~asr_evalkit.evaluators.providers.VLLMProvider` object.
    """

    evaluator: str
    provider: object  # HuggingFaceProvider | VLLMProvider

    @property
    def model_id(self) -> str:
        """Convenience proxy to ``provider.model_id``."""
        return self.provider.model_id

    @property
    def revision(self) -> str:
        """Convenience proxy to ``provider.revision``."""
        return getattr(self.provider, "revision", "main")

    @property
    def device(self) -> str:
        """Convenience proxy to ``provider.device``."""
        return getattr(self.provider, "device", "cuda")

    @property
    def use_fp16(self) -> bool:
        """Convenience proxy to ``provider.use_fp16``."""
        return getattr(self.provider, "use_fp16", False)


@dataclass
class DatasetConfig:
    """Configuration for the evaluation dataset.

    Use the factory class methods :meth:`from_huggingface` and
    :meth:`from_nemo` for convenient construction.

    Parameters
    ----------
    source:
        ``"huggingface"`` or ``"nemo"``.
    path:
        HuggingFace dataset id **or** NeMo manifest file path.
    config:
        HuggingFace dataset configuration (e.g. ``"clean"``).
    split:
        Dataset split (default ``"test"``).
    audio_column:
        Column name for audio data (HF) or audio key (NeMo).
    text_column:
        Column name for reference transcriptions.
    max_samples:
        Cap the number of evaluated samples.
    streaming:
        Use HuggingFace streaming mode.
    batch_size:
        Inference batch size.
    """

    source: str  # "huggingface" or "nemo"
    path: str
    config: Optional[str] = None
    split: str = "test"
    audio_column: str = "audio"
    text_column: str = "text"
    max_samples: Optional[int] = None
    streaming: bool = True
    batch_size: int = 8

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_huggingface(
        cls,
        path: str,
        config: Optional[str] = None,
        split: str = "test",
        audio_column: str = "audio",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        streaming: bool = True,
        batch_size: int = 8,
    ) -> "DatasetConfig":
        """Create a config for a HuggingFace dataset."""
        return cls(
            source="huggingface",
            path=path,
            config=config,
            split=split,
            audio_column=audio_column,
            text_column=text_column,
            max_samples=max_samples,
            streaming=streaming,
            batch_size=batch_size,
        )

    @classmethod
    def from_nemo(
        cls,
        manifest_path: str,
        audio_column: str = "audio_filepath",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        batch_size: int = 8,
    ) -> "DatasetConfig":
        """Create a config for a NeMo manifest file."""
        return cls(
            source="nemo",
            path=manifest_path,
            audio_column=audio_column,
            text_column=text_column,
            max_samples=max_samples,
            streaming=False,
            batch_size=batch_size,
        )


@dataclass
class NormalizerConfig:
    """Configuration for text normalization before metric computation.

    Parameters
    ----------
    lowercase:
        Lowercase the text string
    normalize_unicode:
        Apply NFC normalization
    remove_punctuation:
        Strip punctuation before scoring.
    remove_diacritics:
        Remove accents / diacritical marks.
    remove_extra_whitespace:
        Remove extra spaces inside text.
    language:
        Language code for language-specific rules.
    """

    lowercase: bool = True
    normalize_unicode: bool = True
    remove_punctuation: bool = True
    remove_diacritics: bool = False
    remove_extra_whitespace: bool = True
    language: Optional[str] = None
