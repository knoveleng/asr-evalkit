"""Abstract base class for ASR model evaluators."""

from __future__ import annotations

import json
import os
import tempfile
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

from asr_evalkit.metrics import WERMetric, CERMetric

if TYPE_CHECKING:
    from asr_evalkit.datasets.base import BaseDataset, ASRSample
    from asr_evalkit.normalizers import TextNormalizer
    from asr_evalkit.metrics.base import BaseMetric
    from asr_evalkit.evaluators.providers import HuggingFaceProvider, VLLMProvider, NeMoProvider, BaseProvider


class BaseEvaluator(ABC):
    """Abstract base class for ASR model evaluators.

    ## Input mode

    Each subclass declares ``input_mode = "array"`` or ``"filepath"``.
    :meth:`_dispatch_batch` bridges any mismatch between what the dataset
    yields and what the model expects:

    | Dataset audio | Model input_mode | Action |
    |---|---|---|
    | ``array``    | ``array``    | direct → transcribe_batch_arrays |
    | ``filepath`` | ``filepath`` | direct → transcribe_batch_files  |
    | ``filepath`` | ``array``    | bridge: load via soundfile       |
    | ``array``    | ``filepath`` | bridge: write temp WAV files     |

    ## max_samples

    The cap on evaluated samples is read from ``dataset.max_samples`` —
    **not** passed as a parameter to :meth:`evaluate`.  Set it on the
    dataset object itself when constructing it.

    ## Provider

    Use :class:`~asr_evalkit.evaluators.providers.HuggingFaceProvider` or
    :class:`~asr_evalkit.evaluators.providers.VLLMProvider` as the config
    object passed to :meth:`load_model`.  NeMo-specific loading logic lives
    in the evaluator subclass, not in the provider.
    """

    TARGET_SAMPLE_RATE: int = 16000  # subclasses may override

    def __init__(self):
        self.model = None
        self.processor = None
        self.device = "cpu"

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def description(self) -> str:
        return f"{self.name} ASR evaluator"

    @property
    @abstractmethod
    def supported_providers(self) -> tuple[type, ...]:
        """Tuple of provider classes this evaluator supports."""
        pass

    @property
    @abstractmethod
    def input_mode(self) -> str:
        """``"array"`` or ``"filepath"``."""
        pass

    def load_model(self, provider: "BaseProvider") -> None:
        """Load model weights using a provider config object.

        Enforces the provider type contract then delegates to
        :meth:`_load_model_impl`.  Subclasses must **not** override this
        method — implement :meth:`_load_model_impl` instead.
        """
        if not isinstance(provider, self.supported_providers):
            supported_names = ", ".join(p.__name__ for p in self.supported_providers)
            raise TypeError(
                f"{self.name} expects one of [{supported_names}] but got "
                f"{type(provider).__name__}."
            )
        self._load_model_impl(provider)

    @abstractmethod
    def _load_model_impl(self, provider: "BaseProvider") -> None:
        """Subclass hook: load model weights from the validated provider.

        Called automatically by :meth:`load_model` after the provider type
        has been verified.  Subclasses implement this method instead of
        overriding :meth:`load_model` directly.
        """
        pass

    # ------------------------------------------------------------------
    # Audio preparation
    # ------------------------------------------------------------------

    def _prepare_audio(self, audio_dict: dict) -> np.ndarray:
        """Resample and cast an audio dict to float32 at TARGET_SAMPLE_RATE."""
        array = audio_dict.get("array")
        sr = audio_dict.get("sampling_rate", self.TARGET_SAMPLE_RATE)
        if array is None:
            raise ValueError("Audio dict missing 'array' key.")
        array = np.asarray(array, dtype=np.float32)
        if sr != self.TARGET_SAMPLE_RATE:
            array = librosa.resample(array, orig_sr=sr, target_sr=self.TARGET_SAMPLE_RATE)
        return array

    # ------------------------------------------------------------------
    # Transcription interface
    # ------------------------------------------------------------------

    def transcribe(
        self,
        sample: "ASRSample",
        language: Optional[str] = None,
        **kwargs,
    ) -> str:
        return self._dispatch_batch([sample], language=language, **kwargs)[0]

    def transcribe_batch_arrays(
        self,
        audio_batch: List[dict],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        """Transcribe a batch of ``{"array": ..., "sampling_rate": ...}`` dicts.

        Implement this for models with ``input_mode = "array"``.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} (input_mode='array') must implement "
            "transcribe_batch_arrays()."
        )

    def transcribe_batch_files(
        self,
        file_paths: List[str],
        language: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        """Transcribe a batch of audio files by absolute path.

        Implement this for models with ``input_mode = "filepath"``.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} (input_mode='filepath') must implement "
            "transcribe_batch_files()."
        )

    # ------------------------------------------------------------------
    # Dispatch with automatic bridging
    # ------------------------------------------------------------------

    def _dispatch_batch(
        self,
        batch: List["ASRSample"],
        language: Optional[str],
        **kwargs,
    ) -> List[str]:
        """Route a batch to the correct transcription method.

        Bridges format mismatches transparently.
        """
        if not batch:
            return []

        has_filepath = "filepath" in batch[0].audio

        if has_filepath and self.input_mode == "filepath":
            paths = [s.audio["filepath"] for s in batch]
            return self.transcribe_batch_files(paths, language=language, **kwargs)

        elif not has_filepath and self.input_mode == "array":
            audio_dicts = [s.audio for s in batch]
            return self.transcribe_batch_arrays(audio_dicts, language=language, **kwargs)

        elif has_filepath and self.input_mode == "array":
            # Bridge: load arrays from files
            audio_dicts = []
            for s in batch:
                array, sr = sf.read(s.audio["filepath"], dtype="float32", always_2d=False)
                audio_dicts.append({"array": array, "sampling_rate": sr})
            return self.transcribe_batch_arrays(audio_dicts, language=language, **kwargs)

        else:
            # Bridge: write temp WAV files from arrays
            with tempfile.TemporaryDirectory() as tmp_dir:
                paths = []
                for i, s in enumerate(batch):
                    arr = self._prepare_audio(s.audio)
                    path = os.path.join(tmp_dir, f"audio_{i:04d}.wav")
                    sf.write(path, arr, self.TARGET_SAMPLE_RATE)
                    paths.append(path)
                return self.transcribe_batch_files(paths, language=language, **kwargs)

    # ------------------------------------------------------------------
    # Evaluation loop
    # ------------------------------------------------------------------

    def evaluate(
        self,
        dataset: "BaseDataset",
        normalizer: "TextNormalizer",
        metrics: Optional[List["BaseMetric"]] = None,
        language: Optional[str] = None,
        batch_size: int = 8,
        **kwargs,
    ) -> dict:
        """Run evaluation on a loaded dataset.

        ``max_samples`` is taken from ``dataset.max_samples`` — set it on
        the dataset object, not here.

        Parameters
        ----------
        dataset:
            A :class:`~asr_evalkit.datasets.base.BaseDataset` instance.
            ``dataset.max_samples`` controls how many samples are evaluated.
        normalizer:
            Applied to predictions and references before metric computation.
        language:
            BCP-47 language code, or ``None`` for auto-detect.
        batch_size:
            Inference batch size.
        """
        max_samples = getattr(dataset, "max_samples", None)
        predictions: List[str] = []
        references: List[str] = []
        batch: List["ASRSample"] = []

        print(f"Evaluating on {self.device}...")
        print(f"Batch size: {batch_size}")

        start_time = time.perf_counter()
        with tqdm(total=max_samples, desc="Evaluating") as pbar:
            for sample in dataset.iterate_samples():
                batch.append(sample)
                if len(batch) >= batch_size:
                    preds = self._run_batch(batch, language, **kwargs)
                    predictions.extend(preds)
                    references.extend(s.text for s in batch)
                    pbar.update(len(batch))
                    batch = []

            if batch:
                preds = self._run_batch(batch, language, **kwargs)
                predictions.extend(preds)
                references.extend(s.text for s in batch)
                pbar.update(len(batch))

        if metrics is None:
            metrics = [WERMetric(), CERMetric()]

        if not predictions:
            raise RuntimeError("No predictions generated.")

        predictions_norm = normalizer.normalize_batch(predictions)

        # # Hardcode for reference normalization temporary fix
        # # TODO: Remove text "language None<asr_text>" from references
        references = [ref.split("<asr_text>")[-1] for ref in references]
        references_norm = normalizer.normalize_batch(references)

        end_time = time.perf_counter()
        inference_time_seconds = end_time - start_time

        results = {
            "evaluator": self.name,
            "num_samples": len(predictions),
            "language": language,
            "normalized": True,
            "timestamp": datetime.now().isoformat(),
            "inference_time_seconds": inference_time_seconds,
            "_predictions": predictions,
            "_references": references,
            "_predictions_normalized": predictions_norm,
            "_references_normalized": references_norm,
        }

        for metric in metrics:
            results[metric.name] = metric.compute(predictions_norm, references_norm)

        return results

    def _run_batch(self, batch, language, **kwargs) -> List[str]:
        try:
            return self._dispatch_batch(batch, language=language, **kwargs)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error processing batch: {e}")
            print(f"[WARNING] Returning {len(batch)} empty prediction(s) for failed batch — these will count as errors in WER/CER.")
            return [""] * len(batch)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_results(
        self,
        results: dict,
        output_path: str,
        save_predictions: bool = True,
        prediction_format: str = "paired",
    ) -> None:
        """Persist results dict to JSON."""
        save_data = {k: v for k, v in results.items() if not k.startswith("_")}

        if save_predictions:
            preds = results.get("_predictions_normalized", results.get("_predictions"))
            refs = results.get("_references_normalized", results.get("_references"))
            if preds and refs:
                import jiwer
                if prediction_format == "paired":
                    save_data["predictions"] = [
                        {
                            "reference": r,
                            "prediction": p,
                            "wer": jiwer.wer(r, p) * 100,
                            "cer": jiwer.cer(r, p) * 100,
                        }
                        for r, p in zip(refs, preds)
                    ]
                else:
                    save_data["references"] = refs
                    save_data["predictions"] = preds
                    save_data["predictions_wer"] = [
                        jiwer.wer(r, p) * 100
                        for r, p in zip(refs, preds)
                    ]
                    save_data["predictions_cer"] = [
                        jiwer.cer(r, p) * 100
                        for r, p in zip(refs, preds)
                    ]

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {output_path}")

    def cleanup(self) -> None:
        """Release model weights and CUDA resources.

        Drops references to ``self.model`` and ``self.processor``, then
        synchronises and empties the CUDA cache. This drains PyTorch's
        background CUDA threads *before* the Python interpreter starts its
        finalisation sequence, preventing the
        ``PyGILState_Release: thread state must be current`` fatal error
        that otherwise appears on exit.

        Called automatically by the CLI via :func:`atexit` after results
        have been saved.  Can also be called manually when using the library
        API if you need deterministic GPU memory release.
        """
        import gc

        self.model = None
        self.processor = None

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

        gc.collect()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', input_mode='{self.input_mode}')"
