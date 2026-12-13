"""MNIST / Fashion-MNIST loading (IDX format), cached to disk."""
from __future__ import annotations

import gzip
import os
import urllib.request
from pathlib import Path

import numpy as np


SOURCES = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
}
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CACHE = Path(os.environ.get("SNN_DATA", Path(__file__).resolve().parent.parent / "data"))


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load(name: str = "mnist"):
    """Return ``(x_train, y_train, x_test, y_test)`` as NumPy arrays.

    Images are float32 in [0, 1] shaped (N, 1, 28, 28); labels are int64.
    """
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, fname in FILES.items():
        path = folder / fname
        if not path.exists():
            print(f"downloading {name}/{fname} ...", flush=True)
            tmp = path.with_suffix(".part")
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(SOURCES[name] + fname, timeout=30) as r:
                        tmp.write_bytes(r.read())
                    break
                except OSError:
                    if attempt == 3:
                        raise
            tmp.rename(path)  # only complete files ever get the final name
        out[key] = _read_idx(path)
    to_img = lambda a: (a.astype(np.float32) / 255.0)[:, None, :, :]
    return (
        to_img(out["train_x"]), out["train_y"].astype(np.int64),
        to_img(out["test_x"]), out["test_y"].astype(np.int64),
    )


def poisson_encode(images, T: int, max_rate: float = 1.0, rng=None):
    """Bernoulli rate coding: pixel intensity -> spike probability per step.

    ``images`` (B, C, H, W) -> spikes (T, B, C, H, W).
    """
    rng = rng if rng is not None else np.random.default_rng()
    p = images * max_rate
    return (rng.random((T,) + p.shape, dtype=np.float32) < p).astype(np.float32)


def batches(x, y, batch_size: int, shuffle: bool, rng=None):
    n = len(x)
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        idx = order[i : i + batch_size]
        yield x[idx], y[idx]
