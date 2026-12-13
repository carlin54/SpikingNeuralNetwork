"""Sequential spiking network, readout, loss and optimiser."""
from __future__ import annotations

import math

import numpy as np

from .layers import LIF, AvgPool2D, Conv2D, Dense, Dropout, Flatten, ReLU


class Network:
    """A stack of layers ending in a non-spiking readout.

    The final layer's input current is averaged over the time window to give
    logits (an integrate-only output neuron, as in Lee et al. 2016), and the
    loss is softmax cross-entropy on those logits.
    """

    def __init__(self, layers):
        self.layers = list(layers)

    def build(self, in_shape, seed=0):
        rng = np.random.default_rng(seed)
        shape = tuple(in_shape)
        for layer in self.layers:
            shape = layer.build(shape, rng)
        self.in_shape, self.out_shape = tuple(in_shape), shape
        return self

    # ----------------------------------------------------------------- #
    def forward(self, x, train=False):
        """``x``: (T, B, *in_shape) spikes or currents -> logits (B, classes)."""
        self.T = x.shape[0]
        for layer in self.layers:
            x = layer.forward(x, train=train)
        return x.mean(axis=0)

    def backward(self, g_logits):
        # logits = mean_t z  =>  d/dnet = g / T, where net = sum_t z
        g = g_logits / self.T
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def n_params(self):
        return sum(layer.n_params() for layer in self.layers)

    def spiking_layers(self):
        return [l for l in self.layers if isinstance(l, LIF)]

    def summary(self):
        lines = [f"input {self.in_shape}"]
        for l in self.layers:
            extra = f"  params={l.n_params():,}" if l.params() else ""
            lines.append(f"{type(l).__name__:<10} -> {l.out_shape}{extra}")
        lines.append(f"total params {self.n_params():,}")
        return "\n".join(lines)


def softmax_xent(logits, labels):
    """Mean cross-entropy and its gradient w.r.t. ``logits``."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    idx = np.arange(n)
    loss = -np.log(p[idx, labels] + 1e-12).mean()
    g = p
    g[idx, labels] -= 1.0
    return loss, g / n


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        c1 = 1 - self.b1**self.t
        c2 = 1 - self.b2**self.t
        for (p, g), m, v in zip(self.params, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def spiking_lenet5(tau=20.0, v_th=1.0, pool_v_th=0.75, dropout=0.2):
    """28x28-20C5-P2-50C5-P2-200-10, the network the original repo targeted."""
    return Network(
        [
            Conv2D(20, 5), LIF(v_th, tau), Dropout(dropout),
            AvgPool2D(2), LIF(pool_v_th, tau),
            Conv2D(50, 5), LIF(v_th, tau), Dropout(dropout),
            AvgPool2D(2), LIF(pool_v_th, tau),
            Flatten(),
            Dense(200), LIF(v_th, tau), Dropout(dropout),
            Dense(10),
        ]
    )


def ann_lenet5(dropout=0.2):
    """Same topology with ReLU units: the non-spiking baseline (run at T=1)."""
    return Network(
        [
            Conv2D(20, 5), ReLU(), Dropout(dropout),
            AvgPool2D(2),
            Conv2D(50, 5), ReLU(), Dropout(dropout),
            AvgPool2D(2),
            Flatten(),
            Dense(200), ReLU(), Dropout(dropout),
            Dense(10),
        ]
    )


def spiking_mlp(hidden=(400,), tau=20.0, v_th=1.0, dropout=0.0):
    layers = [Flatten()]
    for h in hidden:
        layers += [Dense(h), LIF(v_th, tau)]
        if dropout:
            layers.append(Dropout(dropout))
    layers.append(Dense(10))
    return Network(layers)


def synaptic_ops(net, input_spikes_per_sample):
    """Synaptic operations per sample for the last ``forward`` call.

    In an event-driven implementation each incoming spike costs one
    accumulate per outgoing synapse, so a weight layer with ``M`` MACs (as an
    ANN) and ``n_in`` inputs costs ``M / n_in`` accumulates per input spike.
    Returns ``(SOPs per sample over the whole window, ANN MACs per sample)``.
    Pooling is ignored in both counts (it is tiny next to the conv layers).
    """
    sops, macs = 0.0, 0.0
    spikes_in = input_spikes_per_sample
    for layer in net.layers:
        if isinstance(layer, (Conv2D, Dense)):
            if isinstance(layer, Conv2D):
                K, Ho, Wo = layer.out_shape
                layer_macs = Ho * Wo * K * layer.W.shape[1]
            else:
                layer_macs = layer.W.size
            macs += layer_macs
            sops += spikes_in * layer_macs / math.prod(layer.in_shape)
        elif isinstance(layer, LIF):
            c = layer.count
            spikes_in = float(c.reshape(c.shape[0], -1).sum(1).mean())
    return sops, macs
