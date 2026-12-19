"""Fast, train-free char/word embeddings for lexical business retrieval."""

from __future__ import annotations

import numpy as np
from sklearn.utils import murmurhash3_32

from .common import Record, words

MODEL_ID = "hashed-charword-v1"
NAME_DIM = 256
ADDRESS_DIM = 256
DIM = NAME_DIM + ADDRESS_DIM
NAME_WEIGHT = 0.8
ADDRESS_WEIGHT = 0.2


def require_cuda() -> None:
    """Fail early unless both CuPy/XGBoost and PyTorch can see the GPU."""
    import cupy as cp
    import torch

    count = cp.cuda.runtime.getDeviceCount()
    if count < 1:
        raise RuntimeError("No CUDA GPU is available to this process")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA; E5 embeddings need the GPU")
    device = cp.cuda.Device(0)
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    torch_name = torch.cuda.get_device_name(0)
    if name != torch_name:
        raise RuntimeError(f"CuPy sees {name}, but PyTorch sees {torch_name}")
    print(f"CUDA ready for CuPy, PyTorch, and XGBoost: {name}", flush=True)


def _field_vector(text: str, dim: int, *, char_ngrams: bool) -> np.ndarray:
    terms = words(text)
    vector = np.zeros(dim, dtype=np.float32)
    features: list[str] = [f"w:{term}" for term in terms]
    features.extend(f"b:{left}_{right}" for left, right in zip(terms, terms[1:]))
    if char_ngrams:
        for term in terms:
            marked = f"^{term}$"
            features.extend(f"c:{marked[i:i + 3]}" for i in range(max(1, len(marked) - 2)))
    for feature in features:
        hashed = int(murmurhash3_32(feature, seed=29, positive=False))
        slot = (hashed & 0x7FFFFFFF) % dim
        vector[slot] += -1.0 if hashed < 0 else 1.0
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


class Encoder:
    """Compatibility interface for the rest of the pipeline; no model download."""

    def __init__(self, cache_dir=None, dim: int = DIM, max_length: int = 128,
                 batch_size: int = 2048) -> None:
        if dim != DIM:
            raise ValueError(f"The hashed encoder uses a fixed {DIM}-dimensional vector")
        self.dim = DIM
        self.batch_size = batch_size

    def encode(self, records: list[Record], *, queries: bool) -> np.ndarray:
        output = np.zeros((len(records), DIM), dtype=np.float32)
        for i, row in enumerate(records):
            name = _field_vector(row.norm_name, NAME_DIM, char_ngrams=True)
            address = _field_vector(row.norm_address, ADDRESS_DIM, char_ngrams=False)
            output[i, :NAME_DIM] = name * NAME_WEIGHT
            output[i, NAME_DIM:] = address * ADDRESS_WEIGHT
        return output
