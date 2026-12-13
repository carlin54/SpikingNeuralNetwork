"""Throughput: original 2020 code vs the rewrite (NumPy engine, Numba engine).

Measures samples/second for inference (forward only) and, for the rewrite,
training (forward + backward + Adam). The legacy code cannot train, so it only
gets an inference number. Writes ``results/throughput.json``.

    python benchmarks/bench_throughput.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from legacy_harness import build_legacy_lenet, legacy_forward, load_legacy_namespace  # noqa: E402
from snn.data import poisson_encode  # noqa: E402
from snn.layers import LIF  # noqa: E402
from snn.network import Adam, softmax_xent, spiking_lenet5  # noqa: E402


def machine_info():
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "cpus": os.cpu_count()}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        info["load_avg_1m_at_start"] = os.getloadavg()[0]
    except OSError:
        pass
    return info


def time_it(fn, repeats):
    fn()  # warm-up (also triggers Numba compilation)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def bench_rewrite(engine, T, batch, repeats=3):
    LIF.engine = engine
    rng = np.random.default_rng(0)
    net = spiking_lenet5().build((1, 28, 28))
    opt = Adam(net.params())
    x = rng.random((batch, 1, 28, 28), dtype=np.float32) * 0.6
    y = rng.integers(0, 10, batch)

    def infer():
        net.forward(poisson_encode(x, T, rng=rng))

    def train_step():
        logits = net.forward(poisson_encode(x, T, rng=rng), train=True)
        _, g = softmax_xent(logits, y)
        net.backward(g)
        opt.step()

    return {"infer": batch / time_it(infer, repeats), "train": batch / time_it(train_step, repeats)}


def main():
    out = {"machine": machine_info(), "results": []}
    for T in (10, 20):
        ns = load_legacy_namespace()
        model = build_legacy_lenet(ns, T)
        imgs = np.random.default_rng(0).random((2, 28, 28)) * 0.6
        sec = time_it(lambda: legacy_forward(ns, model, imgs, T), repeats=1)
        out["results"].append({"impl": "legacy (2020)", "T": T, "batch": 2,
                               "infer_samples_per_s": 2 / sec, "train_samples_per_s": None})
        print(out["results"][-1], flush=True)
        for engine in ("numpy", "numba"):
            r = bench_rewrite(engine, T, batch=64)
            out["results"].append({"impl": f"rewrite ({engine})", "T": T, "batch": 64,
                                   "infer_samples_per_s": r["infer"], "train_samples_per_s": r["train"]})
            print(out["results"][-1], flush=True)
    out["machine"]["load_avg_1m_at_end"] = os.getloadavg()[0]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "throughput.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
