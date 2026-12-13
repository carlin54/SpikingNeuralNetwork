"""Turn the JSON in ``results/`` into the PNGs used by the README.

    python benchmarks/make_plots.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
IMG = ROOT / "docs" / "img"

SNN, ANN, LEGACY = "#257de0", "#f47230", "#00b894"  # fixed roles, never cycled
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2,
    "legend.frameon": False,
})


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMG / name)
    plt.close(fig)
    print("wrote", IMG / name)


def training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, ds in zip(axes, NAMES):
        for kind, color, label in (("snn", SNN, "Spiking (T=20)"), ("ann", ANN, "ANN, same topology")):
            r = load(f"{kind}_{ds}.json")
            if not r:
                continue
            h = r["history"]
            ax.plot([e["epoch"] for e in h], [100 * e["test_acc"] for e in h],
                     color=color, marker="o", markersize=4, label=label)
        ax.set_title(NAMES[ds])
        ax.set_xlabel("epoch")
        ax.set_ylabel("test accuracy (%)")
    axes[0].legend(loc="lower right")
    save(fig, "training_curves.png")


def accuracy_vs_timesteps():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, ds in zip(axes, NAMES):
        rows = load(f"sweep_T_{ds}.json")
        ann = load(f"ann_{ds}.json")
        if not rows:
            continue
        ax.plot([r["T"] for r in rows], [100 * r["acc"] for r in rows],
                color=SNN, marker="o", markersize=4, label="Spiking net")
        if ann:
            ax.axhline(100 * ann["final"]["acc"], color=ANN, linestyle="--", linewidth=1.5,
                       label="ANN")
        ax.axvline(20, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(20, ax.get_ylim()[0], " trained at T=20", color=MUTED, fontsize=8, va="bottom")
        ax.set_title(NAMES[ds])
        ax.set_xlabel("timesteps at inference (T)")
        ax.set_ylabel("test accuracy (%)")
    axes[0].legend(loc="lower right")
    save(fig, "accuracy_vs_timesteps.png")


def synaptic_ops():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, ds in zip(axes, NAMES):
        rows = load(f"sweep_T_{ds}.json")
        if not rows:
            continue
        T = [r["T"] for r in rows]
        ax.plot(T, [r["sops_per_sample"] / 1e6 for r in rows], color=SNN, marker="o",
                markersize=4, label="SNN accumulates (event-driven)")
        ax.axhline(rows[0]["ann_macs_per_sample"] / 1e6, color=ANN, linestyle="--",
                   linewidth=1.5, label="ANN multiply-accumulates")
        ax.set_title(NAMES[ds])
        ax.set_xlabel("timesteps at inference (T)")
        ax.set_ylabel("millions of ops per image")
    axes[0].legend(loc="upper left")
    save(fig, "synaptic_ops.png")


def firing_rates():
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = ["conv1", "pool1", "conv2", "pool2", "fc1"]
    width = 0.38
    for i, (ds, color) in enumerate((("mnist", SNN), ("fashion", LEGACY))):
        r = load(f"snn_{ds}.json")
        if not r or "firing_rate_per_layer" not in r["final"]:
            continue
        rates = [100 * x for x in r["final"]["firing_rate_per_layer"]]
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(rates))]
        ax.bar(xs, rates, width=width, color=color, label=NAMES[ds])
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("spikes per neuron per step (%)")
    ax.set_title("How sparse is it? Mean firing rate per spiking layer")
    ax.legend()
    save(fig, "firing_rates.png")


def throughput():
    r = load("throughput.json")
    if not r:
        return
    rows = [x for x in r["results"] if x["T"] == 20]
    fig, ax = plt.subplots(figsize=(6, 3.0))
    colors = {"legacy (2020)": LEGACY, "rewrite (numpy)": ANN, "rewrite (numba)": SNN}
    names = [x["impl"] for x in rows]
    vals = [x["infer_samples_per_s"] for x in rows]
    ax.barh(names, vals, color=[colors.get(n, MUTED) for n in names], height=0.55)
    for y, v in enumerate(vals):
        ax.text(v * 1.08, y, f"{v:,.1f}/s", va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("inference throughput, images per second (log scale)")
    ax.invert_yaxis()
    load_note = r["machine"].get("load_avg_1m_at_start")
    ax.set_title(f"LeNet-5, T=20, CPU only (load avg ≈ {load_note:.0f} during run)"
                 if load_note is not None else "LeNet-5, T=20, CPU only")
    ax.grid(axis="y", visible=False)
    save(fig, "throughput.png")


if __name__ == "__main__":
    training_curves()
    accuracy_vs_timesteps()
    synaptic_ops()
    firing_rates()
    throughput()
