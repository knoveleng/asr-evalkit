"""ASR Datasets Module.

Provides abstract base class and implementations for dataset loading.

The two built-in loaders return different sample types:

* :class:`HuggingFaceDataset` → ``ASRSample(audio={"array": ..., "sampling_rate": ...}, text=...)``
* :class:`NeMoDataset` → ``ASRSample(audio={"filepath": str}, text=...)``

Example::

    from asr_evalkit.datasets import HuggingFaceDataset, NeMoDataset, ASRSample

    hf_ds = HuggingFaceDataset()
    hf_ds.load("openslr/librispeech_asr", split="test", config="clean", streaming=True)

    nemo_ds = NeMoDataset()
    nemo_ds.load("manifest.jsonl")

    for sample in hf_ds.iterate_samples(max_samples=10):
        # sample.audio = {"array": np.ndarray, "sampling_rate": 16000}
        pass

    for sample in nemo_ds.iterate_samples(max_samples=10):
        # sample.audio = {"filepath": "/path/to/audio.wav"}
        pass
"""

from asr_evalkit.datasets.base import BaseDataset, ASRSample
from asr_evalkit.datasets.registry import DatasetRegistry

# Import implementations to register them
from asr_evalkit.datasets.loaders import HuggingFaceDataset, NeMoDataset

__all__ = [
    "ASRSample",
    "BaseDataset",
    "DatasetRegistry",
    "HuggingFaceDataset",
    "NeMoDataset",
]
