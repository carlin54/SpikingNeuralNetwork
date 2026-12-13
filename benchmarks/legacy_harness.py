"""Load the original 2020 ``legacy/main.py`` without running its script body.

The legacy file downloads MNIST through a third-party ``mnist`` package at
import time and then runs a training call that crashes. For a fair
"before" measurement we execute only its definitions (everything above
``def test_case_dropout``) and build its spiking LeNet-5 exactly as the file
does. Nothing in the legacy code is modified.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

LEGACY = Path(__file__).resolve().parent.parent / "legacy" / "main.py"


def load_legacy_namespace(tau_m=10):
    src = LEGACY.read_text()
    body = src[src.index("import math") : src.index("def test_case_dropout")]
    # ``np.float`` was removed from NumPy in 1.24; the legacy code uses it once
    # in a helper we never call, so no shim is needed for the forward pass.
    ns = {"np": np, "tau_m": tau_m, "__name__": "legacy"}
    exec(compile(body, str(LEGACY), "exec"), ns)
    return ns


def build_legacy_lenet(ns, T, dropout_rate=0.2, tau_m=10):
    m = ns["SpikingNeuralNetwork"]()
    LIF, Conv, Pool, Drop = (ns["LeakyIntegrateAndFire"], ns["Convolution2D"],
                             ns["AveragePool2D"], ns["Dropout"])
    m.add_layer(Conv(kernel_size=(5, 5), strides=(1, 1), number_of_filters=20), LIF(0, 1, tau_m))
    m.add_layer(Drop(probability=dropout_rate))
    m.add_layer(Pool(kernel_size=(2, 2), strides=(2, 2)), LIF(0, 0.75, tau_m))
    m.add_layer(Drop(probability=dropout_rate))
    m.add_layer(Conv(kernel_size=(5, 5), strides=(1, 1), number_of_filters=50), LIF(0, 1, tau_m))
    m.add_layer(Drop(probability=dropout_rate))
    m.add_layer(Pool(kernel_size=(2, 2), strides=(2, 2)), LIF(0, 1, tau_m))
    m.add_layer(Drop(probability=dropout_rate))
    m.add_layer(ns["Flatten"]())
    m.add_layer(ns["Dense"](num_outputs=200), LIF(0, 1, tau_m))
    m.add_layer(ns["Dense"](num_outputs=10), LIF(0, 1, tau_m, fire=False, leaky=True))
    with contextlib.redirect_stdout(io.StringIO()):
        m.build((T, 28, 28, 1))
    return m


def legacy_forward(ns, model, images, T):
    """Encode ``images`` (N, 28, 28) with the legacy encoder and run forward."""
    x = np.array([ns["generate_layer_spike_train"](img, T) for img in images])
    with contextlib.redirect_stdout(io.StringIO()):  # the legacy code prints a lot
        out, _ = model.forward_propagation(x)
    return out
