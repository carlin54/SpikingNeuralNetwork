"""Time each layer's forward pass and the backward pass for one training batch.

    python benchmarks/profile_layers.py --batch 64 --T 20
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snn.data import poisson_encode  # noqa: E402
from snn.network import Adam, softmax_xent, spiking_lenet5  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=64)
p.add_argument("--T", type=int, default=20)
p.add_argument("--iters", type=int, default=3)
a = p.parse_args()

rng = np.random.default_rng(0)
net = spiking_lenet5().build((1, 28, 28))
opt = Adam(net.params())
x = rng.random((a.batch, 1, 28, 28), dtype=np.float32) * 0.5
y = rng.integers(0, 10, a.batch)
for it in range(a.iters):
    t_start = time.perf_counter()
    h = poisson_encode(x, a.T, rng=rng)
    times = [f"encode:{1000 * (time.perf_counter() - t_start):.0f}"]
    for layer in net.layers:
        t0 = time.perf_counter()
        h = layer.forward(h, train=True)
        times.append(f"{type(layer).__name__}:{1000 * (time.perf_counter() - t0):.0f}")
    net.T = a.T
    _, g = softmax_xent(h.mean(0), y)
    t0 = time.perf_counter()
    net.backward(g)
    opt.step()
    now = time.perf_counter()
    print(" ".join(times) + f" | backward:{1000 * (now - t0):.0f} | total:{1000 * (now - t_start):.0f} ms")
