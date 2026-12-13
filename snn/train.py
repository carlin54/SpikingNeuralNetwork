"""Train and evaluate a spiking (or matched ANN) LeNet-5.

Example (from the repo root, inside WSL)::

    python -m snn.train --dataset mnist --model snn --T 20 --epochs 15
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import batches, load, poisson_encode
from .network import Adam, ann_lenet5, softmax_xent, spiking_lenet5, synaptic_ops


def make_model(kind: str, args):
    if kind == "snn":
        return spiking_lenet5(tau=args.tau, dropout=args.dropout)
    if kind == "ann":
        return ann_lenet5(dropout=args.dropout)
    raise ValueError(kind)


def encode(kind, xb, T, rng=None):
    if kind == "ann":
        return xb[None]  # one analog "timestep"
    return poisson_encode(xb, T, rng=rng)


def evaluate(net, kind, x, y, T, batch_size=500, stats=False):
    correct, n = 0, 0
    rates, sops, macs = None, 0.0, 0.0
    rng = np.random.default_rng(1234)  # fixed so evaluation is repeatable
    for xb, yb in batches(x, y, batch_size, shuffle=False):
        inp = encode(kind, xb, T, rng)
        logits = net.forward(inp, train=False)
        correct += int((logits.argmax(1) == yb).sum())
        n += len(yb)
        if stats and kind == "snn":
            r = [float(l.count.mean()) / T for l in net.spiking_layers()]
            rates = r if rates is None else [a + b for a, b in zip(rates, r)]
            s, m = synaptic_ops(net, float(inp.sum()) / len(yb))
            sops += s
            macs = m
    out = {"acc": correct / n}
    if stats and kind == "snn":
        nb = -(-len(x) // batch_size)
        out["firing_rate_per_layer"] = [r / nb for r in rates]
        out["sops_per_sample"] = sops / nb
        out["ann_macs_per_sample"] = macs
    return out


def train(args):
    rng = np.random.default_rng(args.seed)
    xtr, ytr, xte, yte = load(args.dataset)
    if args.limit:
        xtr, ytr = xtr[: args.limit], ytr[: args.limit]
    T = 1 if args.model == "ann" else args.T

    net = make_model(args.model, args).build((1, 28, 28), seed=args.seed)
    print(net.summary(), flush=True)
    opt = Adam(net.params(), lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        if epoch in args.lr_drop:
            opt.lr *= 0.1
        t0 = time.perf_counter()
        losses = []
        correct = 0
        for xb, yb in batches(xtr, ytr, args.batch, shuffle=True, rng=rng):
            logits = net.forward(encode(args.model, xb, T, rng), train=True)
            loss, g = softmax_xent(logits, yb)
            net.backward(g)
            opt.step()
            losses.append(float(loss))
            correct += int((logits.argmax(1) == yb).sum())
        train_time = time.perf_counter() - t0
        ev = evaluate(net, args.model, xte, yte, T, stats=(epoch == args.epochs))
        rec = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "train_acc": correct / len(xtr),
            "test_acc": ev["acc"],
            "epoch_seconds": train_time,
        }
        history.append(rec)
        print(
            f"epoch {epoch:>2}  loss {rec['loss']:.4f}  train {rec['train_acc']:.4f}  "
            f"test {rec['test_acc']:.4f}  ({train_time:.1f}s)",
            flush=True,
        )
    result = {"config": vars(args), "history": history, "final": ev, "params": net.n_params()}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save, *[p for p, _ in net.params()])
    return net, result


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    p.add_argument("--model", default="snn", choices=["snn", "ann"])
    p.add_argument("--T", type=int, default=20, help="timesteps per sample")
    p.add_argument("--tau", type=float, default=20.0, help="membrane time constant (steps)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-drop", type=int, nargs="*", default=[], help="epochs at which lr *= 0.1")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="train on first N samples only")
    p.add_argument("--out", default="", help="write metrics JSON here")
    p.add_argument("--save", default="", help="write weights .npz here")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
