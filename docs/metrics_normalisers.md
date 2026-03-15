# Metrics & Normalisers

## Text Normalisation

Text normalisation is critical for fair ASR evaluation. Differences in casing, punctuation, and Unicode composition can artificially inflate Error Rates even when the spoken content is identical.

ASR EvalKit provides a configurable `NormalizerConfig` object, where basic text normalisation features are **enabled by default** for accurate scoring.

### Python API
```python
from asr_evalkit.config import NormalizerConfig

# Default behaviour (lowercase + Unicode NFC + remove punctuation + remove extra whitespace)
norm_cfg = NormalizerConfig()

# Disable punctuation removal if you explicitly need to score on it.
norm_cfg = NormalizerConfig(remove_punctuation=False)
```

### CLI
```bash
# By default, --lowercase, --normalize-unicode and --remove-punctuation are active.
# To disable them, pass the negated flags:
asr-evalkit --no-lowercase --no-normalize-unicode --no-remove-punctuation ...
```

### Adding Custom Normalisers
To add custom normalisation (e.g. expanding numbers to words, mapping regional spellings), you can create your own custom normalizer class inheriting from `BaseNormalizer`, or directly edit `asr_evalkit/normalizers/text.py`.

Example of a custom normalizer component:
```python
from asr_evalkit.normalizers.base import BaseNormalizer

class CustomNormalizer(BaseNormalizer):
    @property
    def name(self) -> str:
        return "custom"
        
    def normalize(self, text: str) -> str:
        # Example Custom Addition:
        text = text.replace("colour", "color")
        return text.strip()
```

---

## Metrics

ASR EvalKit uses the standard `jiwer` package to compute:
* **WER**: Word Error Rate
* **CER**: Character Error Rate

### Adding Custom Metrics

You can pass custom metric instances directly to the runner.

1. Create a custom metric class extending `BaseMetric`:

```python
from asr_evalkit.metrics.base import BaseMetric

class BLEUMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "bleu"
        
    def compute(self, predictions: list[str], references: list[str]) -> float:
        import sacrebleu
        # sacrebleu expects references as a list of lists
        bleu = sacrebleu.corpus_bleu(predictions, [references])
        return bleu.score
```

2. Pass it to the runner:

```python
runner.run(dataset=hf_dataset, metrics=[BLEUMetric()])
```
