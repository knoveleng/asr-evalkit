# Providers

A `Provider` is the hardware configuration and factory. Its sole job is to deliver an instantiated model and an optional processor into VRAM (`cuda` or `cpu`).

## Creating a Custom Provider

All backend-specific logic (e.g. `transformers`, `nemo`, `vllm`, `onnx`) belongs in a subclass of `BaseProvider`.

### 1. Inherit from `BaseProvider`
```python
from typing import Tuple, Optional, Any
from dataclasses import dataclass
from asr_evalkit.evaluators.providers.base import BaseProvider

@dataclass
class ONNXProvider(BaseProvider):
    model_id: str
    device: str = "cuda"
    num_threads: int = 4

    def load(self, model_cls=None, processor_cls=None) -> Tuple[Any, Any]:
        import onnxruntime as ort
        
        # 1. Resolve effective device and precision using BaseProvider methods
        providers = ["CUDAExecutionProvider"] if self.resolved_device() == "cuda" else ["CPUExecutionProvider"]
        
        # 2. Build the session
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = self.num_threads
        session = ort.InferenceSession(self.model_id, opt, providers=providers)
        
        # 3. Return (model, processor) - processor can be None
        return session, None
```

### 2. Available Base Helpers
`BaseProvider` exposes two functions to handle basic hardware inspection for you:

* **`self.resolved_device() -> str`**: Detects if `torch.cuda.is_available()` and ensures you don't accidentally try to push weights to `cuda` on a CPU machine.
* **`self.resolved_dtype() -> torch.dtype`**: Sensible precision defaults (usually `torch.float32`). Subclass this (like `HuggingFaceProvider` does) if your backend accepts explicit fp16/bf16 flags.

### 3. Add to the CLI
If you want your custom provider to be accessible via the `asr-evalkit` command line, wire the parser in `cli.py` to instantiate `ONNXProvider` and pass via `provider_kwargs`.
