"""Correctness tests: reference implementations and finite-difference gradients."""
import math

import numpy as np
import pytest

from snn import kernels
from snn.layers import LIF, AvgPool2D, Conv2D, Dense, Flatten, col2im, im2col
from snn.network import Network, softmax_xent

rng = np.random.default_rng(0)


def naive_conv(x, W, k):
    """Direct loop convolution, (N, C, H, W) x (K, C*k*k) -> (N, K, Ho, Wo)."""
    N, C, H, Wd = x.shape
    K = W.shape[0]
    Wk = W.reshape(K, C, k, k)
    out = np.zeros((N, K, H - k + 1, Wd - k + 1))
    for n in range(N):
        for f in range(K):
            for i in range(H - k + 1):
                for j in range(Wd - k + 1):
                    out[n, f, i, j] = np.sum(x[n, :, i : i + k, j : j + k] * Wk[f])
    return out


def test_conv_matches_naive_loop():
    layer = Conv2D(4, kernel=3)
    layer.build((2, 7, 6), rng)
    x = rng.random((3, 5, 2, 7, 6), dtype=np.float32)  # (T, B, C, H, W)
    out = layer.forward(x)
    ref = naive_conv(x.reshape(15, 2, 7, 6), layer.W, 3).reshape(out.shape)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_col2im_is_adjoint_of_im2col():
    # <im2col(x), y> == <x, col2im(y)> for any x, y
    x = rng.standard_normal((2, 3, 8, 7))
    cols = im2col(x, 3)
    y = rng.standard_normal(cols.shape)
    assert np.isclose(np.sum(cols * y), np.sum(x * col2im(y, x.shape, 3)))


def test_avgpool_forward_and_backward():
    layer = AvgPool2D(2)
    layer.build((3, 4, 6), rng)
    x = rng.random((2, 5, 3, 4, 6), dtype=np.float32)
    out = layer.forward(x)
    ref = x.reshape(2, 5, 3, 2, 2, 3, 2).mean(axis=(4, 6))
    np.testing.assert_allclose(out, ref, rtol=1e-6)
    g = rng.random((5, 3, 2, 3), dtype=np.float32)
    dx = layer.backward(g)
    # adjoint check on the time-summed input
    a = rng.random((5, 3, 4, 6), dtype=np.float32)
    assert np.isclose(np.sum(layer.forward(a[None])[0] * g), np.sum(a * dx), rtol=1e-5)


def test_lif_single_neuron_by_hand():
    """Constant current 0.4, v_th 1, no leak: spikes at t = 2, 4, 7, 9 (0-based)."""
    lif = LIF(v_th=1.0, tau=None)
    current = np.full((10, 1), 0.4, dtype=np.float32)
    s = lif.forward(current)
    # v: .4 .8 1.2->.2 .6 1.0->0 .4 .8 1.2->.2 .6 1.0->0
    assert s[:, 0].tolist() == [0, 0, 1, 0, 1, 0, 0, 1, 0, 1]
    assert lif.count[0] == 4


def test_lif_leak_slows_firing():
    current = np.full((50, 1), 0.2, dtype=np.float32)
    no_leak = LIF(1.0, None)
    leaky = LIF(1.0, 5.0)
    no_leak.forward(current)
    leaky.forward(current)
    assert leaky.count[0] < no_leak.count[0]


@pytest.mark.skipif(not kernels.AVAILABLE, reason="numba not installed")
@pytest.mark.parametrize("tau", [None, 5.0, 20.0])
def test_numba_and_numpy_engines_agree(tau):
    current = rng.normal(0.3, 0.5, (25, 4, 3, 5)).astype(np.float32)
    results = {}
    for engine in ("numpy", "numba"):
        lif = LIF(0.8, tau)
        lif.engine = engine
        s = lif.forward(current, train=True)
        results[engine] = (s, lif.count, lif.dadnet)
    for a, b in zip(results["numpy"], results["numba"]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def _numeric_grad(f, w, eps=1e-3):
    g = np.zeros_like(w, dtype=np.float64)
    it = np.nditer(w, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = w[i]
        w[i] = old + eps
        hi = f()
        w[i] = old - eps
        lo = f()
        w[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def test_linear_layers_gradient_matches_finite_differences():
    """With T=1 and no spiking units, backward must be the exact gradient."""
    net = Network([Conv2D(3, kernel=3), AvgPool2D(2), Flatten(), Dense(5)])
    net.build((2, 8, 8), seed=1)
    for layer in net.layers:
        if hasattr(layer, "W"):
            layer.W = layer.W.astype(np.float64)
            layer.dW = layer.dW.astype(np.float64)
    x = rng.random((1, 4, 2, 8, 8))
    y = np.array([0, 1, 2, 3])

    def loss():
        return float(softmax_xent(net.forward(x), y)[0])

    _, g = softmax_xent(net.forward(x, train=True), y)
    net.backward(g)
    for layer in (net.layers[0], net.layers[3]):
        analytic = layer.dW.copy()
        numeric = _numeric_grad(loss, layer.W)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


def test_dense_backward_uses_time_summed_input():
    """net = W @ sum_t x(t): gradient over T steps equals gradient on the sum."""
    d = Dense(3)
    d.build((4,), rng)
    x = rng.random((6, 2, 4), dtype=np.float32)
    d.forward(x, train=True)
    g = rng.random((2, 3), dtype=np.float32)
    d.backward(g)
    np.testing.assert_allclose(d.dW, g.T @ x.sum(0), rtol=1e-5)


def test_lee_derivative_formula():
    """Spikes at t=1 and t=4 with tau=10: eps = -(1/2)(1/10)exp(-3/10)."""
    lif = LIF(v_th=1.0, tau=10.0)
    lif.engine = "numpy"
    current = np.zeros((6, 1), dtype=np.float32)
    current[1, 0] = 1.0
    current[4, 0] = 1.0
    lif.forward(current, train=True)
    expected = 1.0 + (-(1 / 2) * (1 / 10) * math.exp(-3 / 10))
    assert lif.count[0] == 2
    assert np.isclose(lif.dadnet[0], expected, rtol=1e-5)


def test_silent_and_saturated_neurons_get_no_gradient():
    """Neuron 0 never fires, 1 fires some steps, 2 fires every step (count capped at T)."""
    lif = LIF(v_th=1.0, tau=None)
    lif.engine = "numpy"
    current = np.zeros((4, 3), dtype=np.float32)
    current[:, 1] = 0.5
    current[:, 2] = 5.0
    lif.forward(current, train=True)
    np.testing.assert_array_equal(lif.count, [0, 2, 4])
    np.testing.assert_array_equal(lif.dadnet, [0.0, 1.0, 0.0])
