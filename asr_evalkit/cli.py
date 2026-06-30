"""Command-line interface for ASR EvalKit.

This module provides the main CLI entry point.  It can be invoked as:

.. code-block:: bash

    # Via the installed command (after ``pip install -e .``)
    asr-evalkit --evaluator whisper --model openai/whisper-large-v3 ...

    # Via Python module execution
    python -m asr_evalkit --evaluator whisper --model openai/whisper-large-v3 ...

Run ``asr-evalkit --help`` for the full list of arguments.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from asr_evalkit.config import ModelConfig, DatasetConfig, NormalizerConfig
from asr_evalkit.runner import Runner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-evalkit",
        description=(
            "ASR EvalKit — evaluate speech recognition models on "
            "HuggingFace or NeMo datasets.\n\n"
            "Example (HuggingFace / Whisper):\n"
            "  asr-evalkit --evaluator whisper \\\n"
            "               --model openai/whisper-large-v3-turbo \\\n"
            "               --dataset openslr/librispeech_asr \\\n"
            "               --dataset-config clean --dataset-split test\n\n"
            "Example (NeMo / Canary):\n"
            "  asr-evalkit --evaluator canary \\\n"
            "               --model nvidia/canary-1b \\\n"
            "               --dataset /path/to/manifest.jsonl \\\n"
            "               --dataset-source nemo\n\n"
            "Example (vLLM / Qwen3-ASR):\n"
            "  asr-evalkit --evaluator qwen3_asr \\\n"
            "               --model Qwen/Qwen3-ASR-0.6B \\\n"
            "               --dataset openslr/librispeech_asr \\\n"
            "               --dataset-config clean --dataset-split test"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- Discovery -------------------------------------------------------
    parser.add_argument(
        "--list-evaluators",
        action="store_true",
        help="List all registered evaluators and exit.",
    )

    # ---- Evaluator / model -----------------------------------------------
    model_group = parser.add_argument_group("model")
    model_group.add_argument(
        "--evaluator",
        type=str,
        metavar="NAME",
        help="Evaluator name (see --list-evaluators).",
    )
    model_group.add_argument(
        "--model",
        type=str,
        metavar="MODEL_ID",
        help="HuggingFace model id or local path.",
    )
    model_group.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Revision/branch of the model to load (default: main).",
    )
    model_group.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to load the model on (default: cuda if available, else cpu).",
    )
    model_group.add_argument(
        "--use-fp16",
        action="store_true",
        help="Load model in half precision (fp16/bf16). Requires CUDA.",
    )
    model_group.add_argument(
        "--use-flash-attention",
        action="store_true",
        help="Enable Flash Attention 2 (HuggingFace models only).",
    )
    # vLLM-specific args (used when the evaluator's provider is VLLMProvider)
    model_group.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        metavar="FRAC",
        help="Fraction of GPU memory vLLM may use (default: 0.8, vLLM models only).",
    )
    model_group.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        metavar="N",
        help="Maximum sequence length for vLLM (default: model default).",
    )
    model_group.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        metavar="N",
        help="Maximum tokens to generate per sample (vLLM models, default: 4096).",
    )
    model_group.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Weight dtype for vLLM models (default: bfloat16).",
    )

    # ---- Dataset ---------------------------------------------------------
    data_group = parser.add_argument_group("dataset")
    data_group.add_argument(
        "--dataset-source",
        type=str,
        default="huggingface",
        choices=["huggingface", "nemo"],
        help="Source format of the dataset (default: huggingface).",
    )
    data_group.add_argument(
        "--dataset",
        type=str,
        metavar="DATASET_PATH",
        help="HuggingFace dataset id (e.g. openslr/librispeech_asr) or NeMo manifest path.",
    )
    data_group.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        metavar="CONFIG",
        help="Dataset configuration / subset (e.g. 'clean').",
    )
    data_group.add_argument(
        "--dataset-split",
        type=str,
        default="test",
        metavar="SPLIT",
        help="Dataset split (default: test).",
    )
    data_group.add_argument(
        "--audio-column",
        type=str,
        default=None,
        help="Name of the audio column (default: audio for HF, audio_filepath for NeMo).",
    )
    data_group.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of the reference text column (default: text).",
    )
    data_group.add_argument(
        "--streaming",
        action="store_true",
        help="Use HuggingFace streaming mode (memory-efficient for large datasets).",
    )

    # ---- Evaluation ------------------------------------------------------
    eval_group = parser.add_argument_group("evaluation")
    eval_group.add_argument(
        "--batch-size",
        type=int,
        default=8,
        metavar="N",
        help="Inference batch size (default: 8).",
    )
    eval_group.add_argument(
        "--max-samples",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of samples to evaluate (default: all).",
    )
    eval_group.add_argument(
        "--language",
        type=str,
        default=None,
        metavar="LANG",
        help="BCP-47 language code, e.g. 'en', 'ta'. Omit for auto-detect.",
    )

    # ---- Normalisation ---------------------------------------------------
    norm_group = parser.add_argument_group("normalisation")
    norm_group.add_argument(
        "--lowercase",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Lowercase all text before scoring (default: True).",
    )
    norm_group.add_argument(
        "--normalize-unicode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply Unicode NFC normalization (default: True).",
    )
    norm_group.add_argument(
        "--remove-punctuation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove punctuation (including global punctuation like zh, ar) before scoring (default: True).",
    )
    norm_group.add_argument(
        "--remove-diacritics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove diacritical marks/accents (default: False).",
    )
    norm_group.add_argument(
        "--remove-extra-whitespace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip extra spaces and normalize whitespace (default: True).",
    )

    # ---- Output ----------------------------------------------------------
    out_group = parser.add_argument_group("output")
    out_group.add_argument(
        "--output-file",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to save evaluation results as a JSON file.",
    )
    out_group.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include per-sample predictions and references in the JSON output (default: True).",
    )
    out_group.add_argument(
        "--prediction-format",
        type=str,
        default="paired",
        choices=["paired", "parallel"],
        help="Format for per-sample predictions: 'paired' (list of dicts) or 'parallel' (two lists). Default: paired.",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    """Main CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    # ---- List evaluators and exit ----------------------------------------
    if args.list_evaluators:
        print("\nAvailable Model Evaluators:")
        print("-" * 44)
        for name in Runner.list_evaluators():
            info = Runner.get_evaluator_info(name)
            print(f"  {name:<20} {info['description']}")
        print()
        return

    # ---- Validate required arguments -------------------------------------
    missing = []
    if not args.evaluator:
        missing.append("--evaluator")
    if not args.model:
        missing.append("--model")
    if not args.dataset:
        missing.append("--dataset")

    if missing:
        parser.error(
            f"The following arguments are required: {', '.join(missing)}\n"
            "Use --list-evaluators to see available evaluators."
        )

    # ---- Build config objects --------------------------------------------
    from asr_evalkit.evaluators.registry import EvaluatorRegistry
    
    try:
        eval_cls = EvaluatorRegistry.get(args.evaluator)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("\nUse --list-evaluators to see available evaluators.")
        sys.exit(1)
        
    try:
        temp_instance = eval_cls.__new__(eval_cls)
        supported = temp_instance.supported_providers
    except Exception as exc:
        print(f"Error accessing supported providers for {args.evaluator}: {exc}", file=sys.stderr)
        sys.exit(1)

    if not supported:
        print(f"Error: Evaluator {args.evaluator} specifies no supported_providers.", file=sys.stderr)
        sys.exit(1)
        
    provider_cls = supported[0]
    provider_name = provider_cls.__name__
    provider_kwargs = {
        "model_id": args.model,
        "revision": args.revision,
    }

    if provider_name == "HuggingFaceProvider":
        provider_kwargs.update({
            "device": args.device,
            "use_fp16": args.use_fp16,
            "use_flash_attention": args.use_flash_attention,
        })
    elif provider_name == "NeMoProvider":
        provider_kwargs.update({"device": args.device})
    elif provider_name == "VLLMProvider":
        provider_kwargs.update({
            "device": args.device,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
        })
        if args.max_model_len is not None:
            provider_kwargs["max_model_len"] = args.max_model_len
    else:
        print(
            f"Warning: unknown provider class '{provider_name}'. "
            "Passing only model_id.",
        )

    provider = provider_cls(**provider_kwargs)

    model_cfg = ModelConfig(
        evaluator=args.evaluator,
        provider=provider,
    )

    if args.dataset_source == "nemo":
        audio_column = args.audio_column or "audio_filepath"
        dataset_cfg = DatasetConfig.from_nemo(
            manifest_path=args.dataset,
            audio_column=audio_column,
            text_column=args.text_column,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
        )
    else:
        audio_column = args.audio_column or "audio"
        dataset_cfg = DatasetConfig.from_huggingface(
            path=args.dataset,
            config=args.dataset_config,
            split=args.dataset_split,
            audio_column=audio_column,
            text_column=args.text_column,
            max_samples=args.max_samples,
            streaming=args.streaming,
            batch_size=args.batch_size,
        )

    norm_cfg = NormalizerConfig(
        lowercase=args.lowercase,
        normalize_unicode=args.normalize_unicode,
        remove_punctuation=args.remove_punctuation,
        remove_diacritics=args.remove_diacritics,
        remove_extra_whitespace=args.remove_extra_whitespace,
        language=args.language,
    )

    # ---- Build Runner and execute ----------------------------------------
    try:
        runner = Runner(model=model_cfg)
    except Exception as exc:
        print(f"Error initializing Runner: {exc}", file=sys.stderr)
        sys.exit(1)

    results = runner.run(
        dataset=dataset_cfg,
        normalizer=norm_cfg,
        language=args.language,
    )
    Runner.print_results(results)

    if args.output_file:
        runner.save(
            results,
            args.output_file,
            save_predictions=args.save_predictions,
            prediction_format=args.prediction_format,
        )

    print("\nEvaluation complete!")

    # Explicitly release the model and flush CUDA state, then hard-exit.
    # PyTorch spawns C++-level background threads that cannot be joined from
    # Python. If we let the interpreter finalize normally those threads race
    # against teardown and produce:
    #   Fatal Python error: PyGILState_Release: thread state must be current
    # os._exit() bypasses Python finalization entirely, sidestepping the race.
    if runner._evaluator is not None:
        runner._evaluator.cleanup()
    os._exit(0)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
