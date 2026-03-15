# Architecture Overview

ASR EvalKit is designed with a strict **Provider-Evaluator** separation to maximise extensibility and code reuse.

## Core Components

### 1. Providers (`asr_evalkit/evaluators/providers/`)
A Provider is a **configuration carrier** and a **factory**. It is responsible for:
- Holding all backend-specific settings (e.g. `use_fp16` for HuggingFace, `gpu_memory_utilization` for vLLM).
- Resolving the target execution device and tensor dtype.
- Instantiating the model and processor weights into VRAM via its `load()` method.

**Why?** This ensures Evaluators never contain hardcoded `from_pretrained()` logic or device introspection. The `BaseProvider` contract guarantees all providers return a `(model, processor)` tuple.

### 2. Evaluators (`asr_evalkit/evaluators/models/`)
An Evaluator is a **model-specific wrapper** responsible for:
- Pre-processing audio (e.g. resampling, feature extraction).
- Running inference (`transcribe()` or `transcribe_batch()`).
- Returning raw text predictions.

**Why?** An evaluator doesn't care *how* a model was loaded—only that it has a loaded model and a processor to execute forward passes.

### 3. Config Objects (`asr_evalkit/config.py`)
Standardised Python `@dataclass` objects (`ModelConfig`, `DatasetConfig`, `NormalizerConfig`) ensure type safety across the Python API and CLI.

### 4. Runner (`asr_evalkit/runner.py`)
The orchestrator. It glues the components together:
1. Validates the `ModelConfig`.
2. Instantiates the metric subsystem (`jiwer`).
3. Iterates over the `Dataset` (HuggingFace streaming or local NeMo).
4. Executes the Evaluator to get predictions.
5. Applies the `Normalizer`.
6. Computes WER/CER.

---

## Data Flow Diagram

```mermaid
graph TD
    User([User CLI / Python API]) --> Runner
    
    subgraph Config
        MC[ModelConfig]
        DC[DatasetConfig]
        NC[NormalizerConfig]
    end
    
    User --> MC
    User --> DC
    User --> NC
    
    MC --> |Holds| Provider
    Provider --> |Instantiates| Weights[(Model Weights)]
    
    Runner --> |Loads| Evaluator
    Evaluator --> |Asks for weights| Provider
    
    Runner --> |Reads audio| Dataset
    Dataset --> Runner
    
    Runner --> |Passes chunk| Evaluator
    Evaluator --> |Transcribed Text| Runner
    
    Runner --> |Normalises| Normalizer
    Runner --> |Computes WER| Metrics
```
