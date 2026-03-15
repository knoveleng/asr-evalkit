"""ASR EvalKit Runner — unified evaluation pipeline.

Example — Provider API (preferred)::

    from asr_evalkit import Runner, ModelConfig, DatasetConfig, NormalizerConfig
    from asr_evalkit.evaluators.providers import HuggingFaceProvider

    provider = HuggingFaceProvider(
        model_id="openai/whisper-large-v3-turbo",
        device="cuda",
        use_fp16=True,
    )
    model = ModelConfig(evaluator="whisper", provider=provider)
    dataset = DatasetConfig.from_huggingface(
        "openslr/librispeech_asr", config="clean", split="test", max_samples=100,
    )
    normalizer = NormalizerConfig(normalize=True, remove_punctuation=True)

    runner = Runner(model=model)
    results = runner.run(dataset=dataset, normalizer=normalizer)
    Runner.print_results(results)
    runner.save(results, "results.json")
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime
from typing import Optional

from asr_evalkit.config import ModelConfig, DatasetConfig, NormalizerConfig
from asr_evalkit.evaluators import EvaluatorRegistry, BaseEvaluator
from asr_evalkit.normalizers import TextNormalizer


class Runner:
    """Unified ASR evaluation runner.

    Accepts either a :class:`ModelConfig` or individual keyword arguments.

    Parameters
    ----------
    model:
        A :class:`ModelConfig` instance (preferred).
    evaluator:
        Evaluator name (used if *model* is ``None``).
    model_id:
        HuggingFace model id (used if *model* is ``None``).
    device / use_fp16 / use_flash_attention:
        Forwarded to :meth:`BaseEvaluator.load_model`.
    """

    def __init__(
        self,
        model: ModelConfig,
    ) -> None:
        self._model_cfg = model
        self._evaluator: Optional[BaseEvaluator] = None
        self._run_history: list[dict] = []

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @staticmethod
    def list_evaluators() -> list[str]:
        """Return all registered evaluator names."""
        return EvaluatorRegistry.list_all()

    @staticmethod
    def get_evaluator_info(name: str) -> dict:
        """Return metadata for a registered evaluator."""
        return EvaluatorRegistry.get_info(name)

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def load_model(self) -> "Runner":
        """Load the model using its provider config.

        Called automatically by :meth:`run` if not called beforehand.
        """
        cfg = self._model_cfg
        self._evaluator = EvaluatorRegistry.create(cfg.evaluator)
        self._evaluator.load_model(cfg.provider)
        return self

    def run(
        self,
        dataset,  # BaseDataset or DatasetConfig
        normalizer: Optional[NormalizerConfig] = None,
        metrics: Optional[list] = None,
        *,
        language: Optional[str] = None,
        **eval_kwargs,
    ) -> dict:
        """Run the full evaluation pipeline.

        Parameters
        ----------
        dataset:
            One of:
            - A :class:`~asr_evalkit.datasets.base.BaseDataset` instance
              (``HuggingFaceDataset``, ``NeMoDataset``, …) — already loaded.
            - A :class:`DatasetConfig` instance.
            - A HuggingFace dataset id string (backward-compatible).
        normalizer:
            A :class:`NormalizerConfig` instance, or ``None`` for defaults.
        """
        from asr_evalkit.datasets.base import BaseDataset

        # --- Resolve normalizer config ---
        if normalizer is None:
            norm_cfg = NormalizerConfig()
        else:
            norm_cfg = normalizer

        # --- Load model lazily ---
        if self._evaluator is None:
            self.load_model()

        norm = self._build_normalizer(norm_cfg)

        # --- Dispatch by dataset type ---
        self.print_evaluation_config(dataset, norm, language, eval_kwargs)

        if isinstance(dataset, BaseDataset):
            # Direct dataset object — evaluate immediately
            results = self._evaluator.evaluate(
                dataset=dataset,
                normalizer=norm,
                metrics=metrics,
                language=language,
                batch_size=getattr(dataset, "batch_size", 8),
                **eval_kwargs,
            )
            results["model_id"] = self._model_cfg.model_id
            results["dataset_id"] = getattr(dataset, "_path", type(dataset).__name__)
            results["dataset_config"] = getattr(dataset, "_config", None)
            results["dataset_split"] = getattr(dataset, "_split", None)
            results["dataset_source"] = dataset.name

        elif isinstance(dataset, DatasetConfig):
            ds_cfg = dataset
            if ds_cfg.source == "nemo":
                results = self._run_nemo(ds_cfg, norm_cfg, metrics=metrics, language=language, **eval_kwargs)
            else:
                results = self._run_huggingface(ds_cfg, norm_cfg, metrics=metrics, language=language, **eval_kwargs)
            results["model_id"] = self._model_cfg.model_id
            results["revision"] = getattr(self._model_cfg, "revision", "main")
            results["dataset_id"] = ds_cfg.path
            results["dataset_config"] = ds_cfg.config
            results["dataset_split"] = ds_cfg.split
            results["dataset_source"] = ds_cfg.source

        else:
            raise TypeError(
                "dataset must be a BaseDataset or DatasetConfig."
            )

        self._run_history.append(results)
        return results

    # ------------------------------------------------------------------
    # Internal: dataset-specific evaluation
    # ------------------------------------------------------------------

    def _build_normalizer(self, norm_cfg: NormalizerConfig) -> TextNormalizer:
        """Construct a normalizer object from a NormalizerConfig."""
        return TextNormalizer(
            lowercase=norm_cfg.lowercase,
            normalize_unicode=norm_cfg.normalize_unicode,
            remove_punctuation=norm_cfg.remove_punctuation,
            remove_diacritics=norm_cfg.remove_diacritics,
            remove_extra_whitespace=norm_cfg.remove_extra_whitespace,
            language=norm_cfg.language,
        )

    def _run_huggingface(
        self,
        ds_cfg: DatasetConfig,
        norm_cfg: NormalizerConfig,
        metrics: Optional[list] = None,
        language: Optional[str] = None,
        **eval_kwargs,
    ) -> dict:
        from asr_evalkit.datasets import HuggingFaceDataset

        hf_ds = HuggingFaceDataset(
            path=ds_cfg.path,
            config=ds_cfg.config,
            split=ds_cfg.split,
            audio_column=ds_cfg.audio_column,
            text_column=ds_cfg.text_column,
            max_samples=ds_cfg.max_samples,
            streaming=ds_cfg.streaming,
        )
        normalizer = self._build_normalizer(norm_cfg)

        return self._evaluator.evaluate(
            dataset=hf_ds,
            normalizer=normalizer,
            metrics=metrics,
            language=language,
            batch_size=ds_cfg.batch_size,
            **eval_kwargs,
        )

    def _run_nemo(
        self,
        ds_cfg: DatasetConfig,
        norm_cfg: NormalizerConfig,
        metrics: Optional[list] = None,
        language: Optional[str] = None,
        **eval_kwargs,
    ) -> dict:
        from asr_evalkit.datasets import NeMoDataset

        nemo_ds = NeMoDataset(
            path=ds_cfg.path,
            audio_column=ds_cfg.audio_column,
            text_column=ds_cfg.text_column,
            max_samples=ds_cfg.max_samples,
        )
        normalizer = self._build_normalizer(norm_cfg)

        return self._evaluator.evaluate(
            dataset=nemo_ds,
            normalizer=normalizer,
            metrics=metrics,
            language=language,
            batch_size=ds_cfg.batch_size,
            **eval_kwargs,
        )

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save(
        self,
        results: dict,
        output_path: str,
        save_predictions: bool = True,
        prediction_format: str = "paired",
    ) -> None:
        """Save evaluation results to a JSON file.

        Always writes a companion ``<stem>_summary.json`` alongside the
        detailed results unless *save_summary* is ``False``.

        Parameters
        ----------
        results:
            Results dict returned by :meth:`run`.
        output_path:
            Destination JSON file path (e.g. ``results/run.json``).
        save_predictions:
            Include per-sample predictions / references in the main file.
        prediction_format:
            ``"paired"`` — list of ``{reference, prediction}`` dicts.
            ``"parallel"`` — two parallel lists.
        """
        if self._evaluator is None:
            raise RuntimeError("No evaluator loaded. Call run() before save().")
        self._evaluator.save_results(
            results,
            output_path,
            save_predictions=save_predictions,
            prediction_format=prediction_format,
        )

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def print_evaluation_config(self, dataset, normalizer: TextNormalizer, language: Optional[str], eval_kwargs: dict) -> None:
        """Print the detailed configuration before starting evaluation."""
        from asr_evalkit.datasets.base import BaseDataset
        from asr_evalkit.config import DatasetConfig
        
        print("\n" + "=" * 60)
        print("EVALUATION CONFIGURATION")
        print("=" * 60)
        
        # Model Info
        print("[Model]")
        print(f"  Evaluator    : {self._model_cfg.evaluator}")
        print(f"  Model ID     : {self._model_cfg.model_id}")
        print(f"  Revision     : {getattr(self._model_cfg, 'revision', 'main')}")
        print(f"  Device       : {self._model_cfg.device}")
        print(f"  FP16         : {getattr(self._model_cfg, 'use_fp16', False)}")
        
        # Dataset Info
        if isinstance(dataset, BaseDataset):
            ds_source = getattr(dataset, "name", "custom")
            ds_path = getattr(dataset, "_path", type(dataset).__name__)
            ds_config = getattr(dataset, "_config", None)
            ds_split = getattr(dataset, "_split", None)
            ds_max = getattr(dataset, "max_samples", None)
        elif isinstance(dataset, DatasetConfig):
            ds_source = dataset.source
            ds_path = dataset.path
            ds_config = dataset.config
            ds_split = dataset.split
            ds_max = dataset.max_samples
        else:
            ds_source = "unknown"
            ds_path = "unknown"
            ds_config = None
            ds_split = None
            ds_max = None
            
        print("\n[Dataset]")
        print(f"  Source       : {ds_source}")
        print(f"  Path         : {ds_path}")
        print(f"  Config       : {ds_config}")
        print(f"  Split        : {ds_split}")
        print(f"  Max Samples  : {ds_max if ds_max is not None else 'All'}")
        
        # Language Info
        print("\n[Language]")
        print(f"  Target Lang  : {language or 'auto-detect'}")
        
        # Normalization Info
        print("\n[Normalization]")
        print(f"  Lowercase         : {normalizer.lowercase}")
        print(f"  Unicode (NFC)     : {normalizer.normalize_unicode}")
        print(f"  Remove Punct      : {normalizer.remove_punctuation}")
        print(f"  Remove Diacritics : {normalizer.remove_diacritics}")
        print(f"  Remove Extra Space: {normalizer.remove_extra_whitespace}")
        
        if eval_kwargs:
            print("\n[Extra Arguments]")
            for k, v in eval_kwargs.items():
                print(f"  {k:<16}: {v}")
                
        print("=" * 60 + "\n")

    @staticmethod
    def print_results(results: dict) -> None:
        """Print a formatted summary of evaluation results."""
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Model     : {results.get('model_id', 'N/A')}")
        dataset_id = results.get("dataset_id", "N/A")
        dataset_cfg = results.get("dataset_config") or "default"
        print(f"Dataset   : {dataset_id} ({dataset_cfg})")
        print(f"Split     : {results.get('dataset_split', 'N/A')}")
        lang = results.get("language") or "auto-detect"
        print(f"Language  : {lang}")
        print(f"Samples   : {results.get('num_samples', 'N/A')}")
        print(f"\nWord Error Rate  (WER): {results['wer']:.2f}%")
        print(f"Character Error Rate (CER): {results['cer']:.2f}%")
        print("=" * 60)

    def __repr__(self) -> str:
        loaded = self._evaluator is not None
        cfg = self._model_cfg
        return (
            f"Runner(evaluator='{cfg.evaluator}', "
            f"model_id='{cfg.model_id}', "
            f"device='{cfg.device}', "
            f"loaded={loaded})"
        )
