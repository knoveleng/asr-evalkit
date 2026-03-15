# Datasets

ASR EvalKit natively supports both HuggingFace datasets and NeMo manifests, providing a unified Python object: the `DatasetConfig`.

## 1. HuggingFace Datasets

When building a `DatasetConfig` from HuggingFace, you can choose to download the whole dataset or stream it block-by-block. 

Streaming is highly recommended for large archives like LibriSpeech and CommonVoice as you avoid multi-GB downloads and start evaluating in seconds.

### Python API
```python
from asr_evalkit.datasets import HuggingFaceDataset

hf_dataset = HuggingFaceDataset(
    "openslr/librispeech_asr",
    config="clean",
    split="test",
    streaming=True,         # Don't download entire dataset
    max_samples=100         # Evaluate first N items
)
```

### CLI
```bash
asr-evalkit \
  --evaluator whisper \
  --model openai/whisper-large-v3-turbo \
  --dataset openslr/librispeech_asr \
  --dataset-config clean \
  --dataset-split test \
  --streaming \
  --audio-column audio \
  --text-column text
```

---

## 2. NeMo Manifest Datasets

If you have pre-computed NeMo Tarred WebDataset manifests (`.jsonl`), you can skip HuggingFace and directly parse the manifest.

A NeMo manifest typically looks like:
```json
{"audio_filepath": "/data/wavs/001.wav", "duration": 3.4, "text": "hello world"}
```

### Python API
```python
from asr_evalkit.datasets import NeMoDataset

nemo_dataset = NeMoDataset(
    "path/to/test_manifest.jsonl",
    audio_column="audio_filepath",
    text_column="text",
    max_samples=100
)
```

### CLI
```bash
asr-evalkit \
  --evaluator canary \
  --model nvidia/canary-1b \
  --dataset /path/to/test_manifest.jsonl \
  --dataset-source nemo \
  --audio-column audio_filepath \
  --text-column text
```


---

## Modifying Existing Dataset Configs
When extending the kit, look inside `asr_evalkit/config.py` at the `DatasetConfig` dataclass. The `runner.py` explicitly expects the dataset implementation to yield standard iterators over audio arrays and texts regardless of the underlying format.
