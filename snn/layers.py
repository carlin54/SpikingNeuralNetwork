"""Layers of a spiking neural network, written out by hand in NumPy.

Tensor layout
-------------
Everything that flows forward is shaped ``(T, B, *shape)``: ``T`` timesteps,
``B`` samples in the batch, then the layer's own shape (``(C, H, W)`` for
feature maps, ``(N,)`` for a vector of neurons). Arrays carrying spikes hold
0.0 / 1.0.

How the network learns (Lee, Delbruck & Pfeiffer, 2016)
-------------------------------------------------------
Spikes are not differentiable, so we cannot backpropagate through them
directly. The trick used here: every synaptic layer (convolution, dense,
average pool) applies the *same* weights at every timestep, so the total
current a neuron receives over the whole window is exactly

    net = W @ a_prev          where a_prev = spike counts of the layer below.

We then treat a LIF neuron's spike count ``a`` as a smooth function of
``net``. A non-leaky neuron that subtracts ``v_th`` on every spike fires about
``net / v_th`` times, so ``da/dnet ~= 1/v_th``. A leaky neuron loses some
charge between spikes; Lee et al. correct for that with

    da/dnet ~= (1/v_th) * (1 + eps)
    eps = -(1/gamma) * sum_k (1/tau) * exp(-(t_k - t_{k-1}) / tau)

where ``gamma`` is the neuron's spike count and ``t_k`` are its spike times.
Neurons that never fired get zero gradient.

One addition to the paper: a neuron fires at most once per timestep, so its
count is capped at ``T``. A neuron that fired on every step is saturated:
more input current cannot raise its count, so it also gets zero gradient.
Without this, training drives the deeper layers into firing on every step
and accuracy collapses (the spiking LeNet stalled around 70% on MNIST).

So the forward pass simulates the network timestep by timestep, and the
backward pass runs once per sample on spike counts. Each layer only keeps
time-summed quantities for the backward pass.
"""
from __future__ import annotations

import math

import numpy as np

from . import kernels

FLOAT = np.float32


class Layer:
    """Base class.

    ``forward(x)`` maps ``(T, B, *in_shape)`` -> ``(T, B, *out_shape)``.
    ``backward(g)`` maps d(loss)/d(summed output) ``(B, *out_shape)`` to
    d(loss)/d(summed input) ``(B, *in_shape)`` and fills in weight gradients.
    """

    def build(self, in_shape, rng):
        self.in_shape = self.out_shape = tuple(in_shape)
        return self.out_shape

    def forward(self, x, train=False):
        raise NotImplementedError

    def backward(self, g):
        raise NotImplementedError

    def params(self):
        """``[weights, gradient]`` pairs."""
        return []

    def n_params(self):
        return sum(p.size for p, _ in self.params())


# =========================================================================== #
# Spiking neurons
# =========================================================================== #
class LIF(Layer):
    """A population of leaky integrate-and-fire neurons.

    Every timestep, for every neuron::

        v = v * exp(-1/tau)      # leak: membrane potential decays toward 0
        v = v + input_current    # integrate: add this step's synaptic input
        if v >= v_th:            # threshold crossed?
            emit a spike         #   output 1 for this timestep
            v = v - v_th         #   reset by subtraction (keeps leftover charge)

    ``tau=None`` turns off the leak (a plain integrate-and-fire neuron).

    Two interchangeable engines run this: ``"numpy"`` (below, steps the whole
    population one timestep at a time) and ``"numba"`` (``kernels.py``, the
    same loop compiled per neuron and run across CPU cores). The class-level
    ``engine`` picks one; tests check they produce identical spikes.
    """

    engine = "numba" if kernels.AVAILABLE else "numpy"

    def __init__(self, v_th=1.0, tau=20.0):
        self.v_th = v_th
        self.tau = tau

    def forward(self, current, train=False):
        decay = FLOAT(math.exp(-1.0 / self.tau) if self.tau else 1.0)
        if self.engine == "numba":
            spikes, n_spikes, leak_sum = self._forward_numba(current, decay, train)
        else:
            spikes, n_spikes, leak_sum = self._forward_numpy(current, decay, train)
        self.count = n_spikes
        if train:
            self.dadnet = self._spike_count_derivative(n_spikes, leak_sum, current.shape[0])
        return spikes

    def _forward_numba(self, current, decay, train):
        T, shape = current.shape[0], current.shape[1:]
        flat = np.ascontiguousarray(current, dtype=FLOAT).reshape(T, -1)
        spikes = np.empty_like(flat)
        n_spikes = np.empty(flat.shape[1], dtype=FLOAT)
        leak_sum = np.empty_like(n_spikes)
        kernels.lif_forward(flat, FLOAT(self.v_th), decay, bool(train and self.tau),
                            spikes, n_spikes, leak_sum)
        return spikes.reshape(current.shape), n_spikes.reshape(shape), leak_sum.reshape(shape)

    def _forward_numpy(self, current, decay, train):
        T = current.shape[0]
        v = np.zeros(current.shape[1:], dtype=FLOAT)        # membrane potential
        spikes = np.empty_like(current)                      # output spike trains
        n_spikes = np.zeros_like(v)                          # spikes per neuron so far
        trace = np.zeros_like(v)                             # exp(-(t - t_last) / tau)
        leak_sum = np.zeros_like(v)                          # the sum in Lee's eps

        for t in range(T):
            v *= decay                                       # leak
            v += current[t]                                  # integrate
            spike = spikes[t]
            np.greater_equal(v, self.v_th, out=spike, casting="unsafe")  # fire? (1.0 / 0.0)
            v -= spike * self.v_th                           # reset by subtraction

            if train and self.tau:
                # trace decays like the membrane since each neuron's last
                # spike, so at a repeat spike it equals exp(-(t_k - t_{k-1}) / tau).
                trace *= decay
                leak_sum += spike * (n_spikes > 0) * trace
                trace += spike * (1.0 - trace)               # restart at 1 on a spike
            n_spikes += spike
        return spikes, n_spikes, leak_sum

    def _spike_count_derivative(self, n_spikes, leak_sum, T):
        """da/dnet = (1/v_th)(1 + eps) for neurons that fired but not every step, else 0."""
        fired = n_spikes > 0
        active = fired & (n_spikes < T)  # a saturated neuron cannot fire more
        eps = np.zeros_like(n_spikes)
        if self.tau:
            eps[fired] = -leak_sum[fired] / (self.tau * n_spikes[fired])
        return np.where(active, (1.0 + eps) / self.v_th, 0.0).astype(FLOAT)

    def backward(self, g):
        return g * self.dadnet

    def __repr__(self):
        return f"LIF(v_th={self.v_th}, tau={self.tau})"


class ReLU(Layer):
    """Only used by the matched non-spiking baseline (run with T=1)."""

    def forward(self, z, train=False):
        if train:
            self.mask = (z.sum(0) > 0).astype(FLOAT)
        return np.maximum(z, 0)

    def backward(self, g):
        return g * self.mask


# =========================================================================== #
# Synapses: linear layers applied identically at every timestep
# =========================================================================== #
def im2col(x, k, stride=1):
    """Unfold every ``k x k`` patch of ``x`` (N, C, H, W) into a row.

    Returns a (N*Ho*Wo, C*k*k) matrix so a convolution becomes one matmul.
    Uses a strided view, so no Python loop over positions.
    """
    x = np.ascontiguousarray(x)
    N, C, H, W = x.shape
    Ho, Wo = (H - k) // stride + 1, (W - k) // stride + 1
    sN, sC, sH, sW = x.strides
    patches = np.lib.stride_tricks.as_strided(
        x, (N, Ho, Wo, C, k, k), (sN, sH * stride, sW * stride, sC, sH, sW)
    )
    return patches.reshape(N * Ho * Wo, C * k * k)


def col2im(cols, x_shape, k, stride=1):
    """Adjoint of :func:`im2col`: add each patch's gradient back into place."""
    N, C, H, W = x_shape
    Ho, Wo = (H - k) // stride + 1, (W - k) // stride + 1
    cols = cols.reshape(N, Ho, Wo, C, k, k)
    dx = np.zeros(x_shape, dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            dx[:, :, i : i + stride * Ho : stride, j : j + stride * Wo : stride] += (
                cols[..., i, j].transpose(0, 3, 1, 2)
            )
    return dx


class Conv2D(Layer):
    """Convolution (valid padding, no bias): ``filters`` maps of ``k x k`` synapses."""

    def __init__(self, filters, kernel=5, stride=1, kappa=2.0):
        self.filters, self.k, self.stride, self.kappa = filters, kernel, stride, kappa

    def build(self, in_shape, rng):
        C, H, W = in_shape
        fan_in = C * self.k * self.k
        # Zero-mean Gaussian with std sqrt(kappa / fan_in), as in Lee et al.
        self.W = rng.normal(0, math.sqrt(self.kappa / fan_in), (self.filters, fan_in)).astype(FLOAT)
        self.dW = np.zeros_like(self.W)
        self.in_shape = tuple(in_shape)
        self.out_shape = (self.filters, (H - self.k) // self.stride + 1, (W - self.k) // self.stride + 1)
        return self.out_shape

    def _apply(self, x):
        """Convolve a stack of frames (N, C, H, W) -> (N, K, Ho, Wo)."""
        K, Ho, Wo = self.out_shape
        z = im2col(x, self.k, self.stride) @ self.W.T
        return z.reshape(len(x), Ho, Wo, K).transpose(0, 3, 1, 2)

    def forward(self, spikes, train=False):
        T, Bn = spikes.shape[:2]
        # The weights are the same at every timestep, so all T*B frames go
        # through one matmul (in chunks to bound the im2col buffer's memory).
        frames = spikes.reshape((T * Bn,) + self.in_shape)
        per_chunk = max(1, 20_000_000 // (self.out_shape[1] * self.out_shape[2] * self.W.shape[1]))
        out = np.concatenate(
            [self._apply(frames[i : i + per_chunk]) for i in range(0, len(frames), per_chunk)]
        )
        if train:
            self.a_in = spikes.sum(0)  # input spike counts, for the backward pass
        return out.reshape((T, Bn) + self.out_shape)

    def backward(self, g):
        g_rows = g.transpose(0, 2, 3, 1).reshape(-1, self.filters)
        self.dW[...] = g_rows.T @ im2col(self.a_in, self.k, self.stride)
        return col2im(g_rows @ self.W, self.a_in.shape, self.k, self.stride)

    def params(self):
        return [[self.W, self.dW]]


class Dense(Layer):
    """Fully connected synapses: every input neuron to every output neuron."""

    def __init__(self, units, kappa=2.0):
        self.units, self.kappa = units, kappa

    def build(self, in_shape, rng):
        (n_in,) = in_shape
        self.W = rng.normal(0, math.sqrt(self.kappa / n_in), (self.units, n_in)).astype(FLOAT)
        self.dW = np.zeros_like(self.W)
        self.in_shape, self.out_shape = tuple(in_shape), (self.units,)
        return self.out_shape

    def forward(self, spikes, train=False):
        if train:
            self.a_in = spikes.sum(0)
        return spikes @ self.W.T  # current into each output neuron, per timestep

    def backward(self, g):
        self.dW[...] = g.T @ self.a_in
        return g @ self.W

    def params(self):
        return [[self.W, self.dW]]


class AvgPool2D(Layer):
    """Non-overlapping ``k x k`` average pooling (a fixed synapse of weight 1/k^2)."""

    def __init__(self, k=2):
        self.k = k

    def build(self, in_shape, rng):
        C, H, W = in_shape
        assert H % self.k == 0 and W % self.k == 0, "pool must tile the input"
        self.in_shape, self.out_shape = tuple(in_shape), (C, H // self.k, W // self.k)
        return self.out_shape

    def forward(self, x, train=False):
        # Average the k*k neurons of each window by summing k*k strided slices.
        k = self.k
        out = sum(x[..., i::k, j::k] for i in range(k) for j in range(k))
        return out * FLOAT(1.0 / (k * k))

    def backward(self, g):
        k = self.k
        Bn, C, Ho, Wo = g.shape
        g = np.broadcast_to(g[:, :, :, None, :, None] / (k * k), (Bn, C, Ho, k, Wo, k))
        return g.reshape((Bn,) + self.in_shape)


class Flatten(Layer):
    def build(self, in_shape, rng):
        self.in_shape, self.out_shape = tuple(in_shape), (math.prod(in_shape),)
        return self.out_shape

    def forward(self, x, train=False):
        return x.reshape(x.shape[: x.ndim - len(self.in_shape)] + self.out_shape)

    def backward(self, g):
        return g.reshape((g.shape[0],) + self.in_shape)


class Dropout(Layer):
    """Silences a random subset of neurons for the whole time window of a sample."""

    def __init__(self, p=0.2):
        self.p = p

    def build(self, in_shape, rng):
        self.rng = rng
        return super().build(in_shape, rng)

    def forward(self, x, train=False):
        if not train or self.p == 0:
            self.mask = None
            return x
        keep = 1.0 - self.p
        self.mask = (self.rng.random(x.shape[1:], dtype=FLOAT) < keep).astype(FLOAT) / keep
        return x * self.mask

    def backward(self, g):
        return g if self.mask is None else g * self.mask
