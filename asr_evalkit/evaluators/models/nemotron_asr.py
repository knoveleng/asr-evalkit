"""NVIDIA Nemotron 3.5 ASR model evaluator (NeMo native file-path model)."""

from __future__ import annotations

import re
from typing import List, Optional

import torch

from asr_evalkit.evaluators.base import BaseEvaluator
from asr_evalkit.evaluators.registry import EvaluatorRegistry
from asr_evalkit.evaluators.providers import NeMoProvider


BCP47_TO_LOCALE = {
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "it": "it-IT",
    "pt": "pt-BR",
    "nl": "nl-NL",
    "de": "de-DE",
    "tr": "tr-TR",
    "ru": "ru-RU",
    "ar": "ar-AR",
    "hi": "hi-IN",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "vi": "vi-VN",
    "uk": "uk-UA",
    "pl": "pl-PL",
    "sv": "sv-SE",
    "cs": "cs-CZ",
    "nb": "nb-NO",
    "da": "da-DK",
    "bg": "bg-BG",
    "fi": "fi-FI",
    "hr": "hr-HR",
    "sk": "sk-SK",
    "zh": "zh-CN",
    "hu": "hu-HU",
    "ro": "ro-RO",
    "et": "et-EE",
    "el": "el-GR",
    "lt": "lt-LT",
    "lv": "lv-LV",
    "mt": "mt-MT",
    "sl": "sl-SI",
    "he": "he-IL",
    "th": "th-TH",
    "nn": "nn-NO",
    "en-US": "en-US",
    "en-GB": "en-GB",
    "es-US": "es-US",
    "es-ES": "es-ES",
    "fr-FR": "fr-FR",
    "fr-CA": "fr-CA",
    "pt-BR": "pt-BR",
    "pt-PT": "pt-PT",
}

LANG_TAG_PATTERN = re.compile(r"<\w+(?:-\w+)?>")


@EvaluatorRegistry.register("nemotron_asr")
class NemotronASREvaluator(BaseEvaluator):
    """Evaluator for NVIDIA Nemotron 3.5 ASR streaming models.

    ``input_mode = "filepath"`` — NeMo model receives file paths.

    This is a prompt-conditioned multilingual model supporting 40
    language-locales through language-ID prompt conditioning.
    Uses ``target_lang="auto"`` for automatic language detection
    when no language is specified.

    Example::

        from asr_evalkit import NeMoProvider, ModelConfig, Runner

        provider = NeMoProvider(
            "nvidia/nemotron-3.5-asr-streaming-0.6b",
            device="cuda",
        )
        model = ModelConfig(evaluator="nemotron_asr", provider=provider)
    """

    @property
    def name(self) -> str:
        return "nemotron_asr"

    @property
    def description(self) -> str:
        return "NVIDIA Nemotron 3.5 ASR streaming multilingual evaluator"

    @property
    def supported_providers(self) -> tuple[type, ...]:
        return (NeMoProvider,)

    @property
    def input_mode(self) -> str:
        return "filepath"

    def _load_model_impl(self, provider: "BaseProvider") -> None:
        print(f"Loading Nemotron ASR model: {provider.model_id}")
        self.model, _ = provider.load()
        self.device = provider.resolved_device()

        original_setup_dl = self.model._setup_transcribe_dataloader

        def patched_setup_dl(config):
            dataloader = original_setup_dl(config)
            dataset = dataloader.dataset if hasattr(dataloader, "dataset") else dataloader

            for candidate in [dataset]:
                if isinstance(candidate, torch.utils.data.ConcatDataset):
                    for ds in candidate.datasets:
                        self._inject_auto_mode(ds)
                else:
                    self._inject_auto_mode(candidate)

            return dataloader

        self.model._setup_transcribe_dataloader = patched_setup_dl

    @staticmethod
    def _inject_auto_mode(dataset):
        if hasattr(dataset, "default_prompt_mode"):
            dataset.default_prompt_mode = "auto"

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        return self._transcribe_files(file_paths, language)

    def _transcribe_files(
        self, file_paths: List[str], language: Optional[str]
    ) -> List[str]:
        target_lang = self._resolve_language(language)

        with torch.no_grad():
            outputs = self.model.transcribe(file_paths, target_lang=target_lang)

        transcriptions = []
        for o in outputs:
            text = o.text if hasattr(o, "text") else str(o)
            text = LANG_TAG_PATTERN.sub("", text).strip()
            transcriptions.append(text)

        return transcriptions

    @staticmethod
    def _resolve_language(language: Optional[str]) -> str:
        if language is None:
            return "auto"

        key = language.lower()
        if "-" in key:
            parts = key.split("-", 1)
            key = f"{parts[0]}-{parts[1].upper()}"

        return BCP47_TO_LOCALE.get(key, "auto")

    @staticmethod
    def _strip_lang_tags(text: str) -> str:
        return LANG_TAG_PATTERN.sub("", text).strip()

    def __repr__(self) -> str:
        return f"NemotronASREvaluator(name='{self.name}', input_mode='{self.input_mode}')"
