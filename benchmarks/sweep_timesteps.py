"""Accuracy and spike cost vs. simulation length, for an already-trained SNN.

A spiking net can trade latency for accuracy at inference time: run it for
fewer timesteps and it answers sooner but sees fewer spikes. Loads weights
saved by ``snn.train --save`` and evaluates on the test set at several T.

    python benchmarks/sweep_timesteps.py results/snn_mnist.npz --dataset mnist
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from snn.data import load  # noqa: E402
from snn.network import spiking_lenet5  # noqa: E402
from snn.train import evaluate  # noqa: E402


def load_weights(net, path):
    arrays = np.load(path)
    for (p, _), key in zip(net.params(), sorted(arrays.files, key=lambda k: int(k.split("_")[1]))):
        p[...] = arrays[key]
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--tau", type=float, default=20.0)
    ap.add_argument("--steps", type=int, nargs="*", default=[1, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60])
    ap.add_argument("--n", type=int, default=10000, help="test samples to use")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    _, _, xte, yte = load(a.dataset)
    xte, yte = xte[: a.n], yte[: a.n]
    net = load_weights(spiking_lenet5(tau=a.tau).build((1, 28, 28)), a.weights)
    rows = []
    for T in a.steps:
        r = evaluate(net, "snn", xte, yte, T, stats=True)
        r["T"] = T
        rows.append(r)
        print(f"T={T:>3}  acc={r['acc']:.4f}  SOPs/sample={r['sops_per_sample']:.3g}", flush=True)
    out = a.out or str(ROOT / "results" / f"sweep_T_{a.dataset}.json")
    Path(out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
