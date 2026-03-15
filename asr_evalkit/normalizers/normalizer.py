"""Text normalizer implementations for ASR evaluation.

Contains both the general-purpose :class:`TextNormalizer` and the
:class:`MultilingualNormalizer` which extends it with per-language
rule dispatch.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Dict

from asr_evalkit.normalizers.base import BaseNormalizer
from asr_evalkit.normalizers.registry import NormalizerRegistry


# =============================================================================
# TextNormalizer
# =============================================================================


@NormalizerRegistry.register("text")
class TextNormalizer(BaseNormalizer):
    """General-purpose text normalizer for ASR metric computation.

    Provides configurable text normalization including:
    - Unicode normalization (NFC)
    - Punctuation removal
    - Lowercasing
    - Diacritics removal
    - Whitespace normalization
    - Language-specific rules

    Example::

        normalizer = TextNormalizer(remove_punctuation=True, lowercase=True)
        normalized = normalizer.normalize("Hello, World!")
        # Output: "hello world"
    """

    def __init__(
        self,
        remove_punctuation: bool = True,
        lowercase: bool = True,
        remove_diacritics: bool = False,
        normalize_unicode: bool = True,
        remove_extra_whitespace: bool = True,
        language: Optional[str] = None,
    ):
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.remove_diacritics = remove_diacritics
        self.normalize_unicode = normalize_unicode
        self.remove_extra_whitespace = remove_extra_whitespace
        self.language = language

    @property
    def name(self) -> str:
        return "text"

    @property
    def description(self) -> str:
        return "General-purpose text normalizer with configurable options"

    def normalize(self, text: str, language: Optional[str] = None) -> str:
        """Normalize a single text string.

        Parameters
        ----------
        text:
            Input text.
        language:
            Optional language override for this call (uses ``self.language``
            if not provided).
        """
        if not text:
            return ""

        # Unicode normalization (NFC)
        if self.normalize_unicode:
            text = unicodedata.normalize("NFC", text)

        # Language-specific preprocessing
        lang = (language or self.language or "").lower()
        if lang:
            text = self._language_specific_normalization(text, lang)

        # Remove diacritics (accents)
        if self.remove_diacritics:
            text = self._remove_diacritics(text)

        # Lowercase
        if self.lowercase:
            text = text.lower()

        if self.remove_punctuation:
            text = self._remove_punctuation(text)

        # Normalize whitespace
        if self.remove_extra_whitespace:
            text = self._normalize_whitespace(text)

        # Global CJK cleanup: remove spaces between Chinese characters
        # and convert fullwidth to halfwidth. Because punctuation removal
        # might insert spaces, we do this at the very end.
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
        text = self._fullwidth_to_halfwidth(text)

        return text.strip()

    def normalize_batch(
        self,
        texts: List[str],
        languages: Optional[List[Optional[str]]] = None,
    ) -> List[str]:
        """Normalize a list of texts.

        Parameters
        ----------
        texts:
            Input texts.
        languages:
            Optional per-text language codes.
        """
        if languages is None:
            return [self.normalize(t) for t in texts]
        return [self.normalize(t, lang) for t, lang in zip(texts, languages)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _language_specific_normalization(self, text: str, lang: str) -> str:
        # Add any before-punctuation language-specific logic here
        return text

    def _remove_diacritics(self, text: str) -> str:
        nfd = unicodedata.normalize("NFD", text)
        return unicodedata.normalize(
            "NFC",
            "".join(c for c in nfd if unicodedata.category(c) != "Mn"),
        )

    def _remove_punctuation(self, text: str) -> str:
        # Standard unicode punctuation categories
        cats = {"Pc", "Pd", "Pe", "Pf", "Pi", "Po", "Ps"}
        text = "".join(c for c in text if unicodedata.category(c) not in cats)
        # Additional global/CJK punctuation removal
        text = re.sub(r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~，。、！？；：”（）《》【】「」『』—…·]', " ", text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _fullwidth_to_halfwidth(self, text: str) -> str:
        result = []
        for char in text:
            code = ord(char)
            if 0xFF01 <= code <= 0xFF5E:
                result.append(chr(code - 0xFEE0))
            elif code == 0x3000:
                result.append(" ")
            else:
                result.append(char)
        return "".join(result)
