"""ASR-EvalKit: ASR Model Evaluation Toolkit.

A modular toolkit for evaluating automatic speech recognition (ASR) models
with support for multiple datasets, metrics, and normalizers.

Config-based Python API::

    from asr_evalkit import Runner, ModelConfig, DatasetConfig, NormalizerConfig

    model = ModelConfig(evaluator="whisper", model_id="openai/whisper-large-v3")
    dataset = DatasetConfig.from_huggingface(
        "openslr/librispeech_asr", config="clean", split="test", max_samples=100,
    )
    normalizer = NormalizerConfig(normalize=True, remove_punctuation=True)

    runner = Runner(model=model)
    results = runner.run(dataset=dataset, normalizer=normalizer)
    Runner.print_results(results)
    runner.save(results, "results.json")
    runner.save_summary("summary.json")

Legacy kwargs API (backward-compatible)::

    runner = Runner(evaluator="whisper", model_id="openai/whisper-large-v3")
    results = runner.run(
        dataset="openslr/librispeech_asr",
        dataset_config="clean", split="test", max_samples=100,
    )

CLI::

    python -m asr_evalkit --evaluator whisper --model openai/whisper-large-v3 \\
        --dataset openslr/librispeech_asr --dataset-config clean --dataset-split test
"""

__version__ = "0.1.0"

# High-level API
from asr_evalkit.runner import Runner
from asr_evalkit.config import ModelConfig, DatasetConfig, NormalizerConfig

# Low-level components
from asr_evalkit.evaluators import (
    BaseEvaluator,
    EvaluatorRegistry,
)
from asr_evalkit.evaluators.providers import (
    BaseProvider,
    HuggingFaceProvider,
    VLLMProvider,
    NeMoProvider,
)
from asr_evalkit.normalizers import NormalizerRegistry, TextNormalizer
from asr_evalkit.datasets import DatasetRegistry, HuggingFaceDataset, NeMoDataset, ASRSample

__all__ = [
    # Version
    "__version__",
    # High-level runner + configs
    "Runner",
    "ModelConfig",
    "DatasetConfig",
    "NormalizerConfig",
    # Providers
    "BaseProvider",
    "HuggingFaceProvider",
    "VLLMProvider",
    "NeMoProvider",
    # Evaluators
    "EvaluatorRegistry",
    "BaseEvaluator",
    # Metrics
    "MetricRegistry",
    "WERMetric",
    "CERMetric",
    "NormalizerRegistry",
    "TextNormalizer",
    # Datasets
    "DatasetRegistry",
    "HuggingFaceDataset",
    "NeMoDataset",
    "ASRSample",
]
