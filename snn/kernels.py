"""Compiled per-neuron kernels (Numba), with the same maths as the NumPy code.

The NumPy implementation in ``layers.LIF`` steps a whole population at once.
That is easy to read but each timestep makes several passes over memory. Here
the loop is written the way you'd describe a neuron: for each neuron, walk
through time, leak, integrate, fire, reset. Numba compiles it to machine code
and runs neurons in parallel across CPU cores (``prange``).

``tests/test_layers.py`` checks the two implementations agree exactly.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    AVAILABLE = True
except ImportError:  # pragma: no cover - numba is optional
    AVAILABLE = False


if AVAILABLE:

    @njit(parallel=True, cache=True)
    def lif_forward(current, v_th, decay, track_leak, spikes, n_spikes, leak_sum):
        """Simulate ``N`` LIF neurons for ``T`` steps.

        current  : (T, N) input current per timestep
        spikes   : (T, N) output, written in place (0.0 / 1.0)
        n_spikes : (N,)   output, spike count per neuron
        leak_sum : (N,)   output, sum_k exp(-(t_k - t_{k-1}) / tau) over repeat spikes
        """
        T, N = current.shape
        for i in prange(N):
            v = np.float32(0.0)      # membrane potential
            count = np.float32(0.0)
            trace = np.float32(0.0)  # decays since this neuron's last spike
            leak = np.float32(0.0)
            for t in range(T):
                v = v * decay + current[t, i]        # leak, then integrate
                trace = trace * decay
                if v >= v_th:                        # threshold crossed
                    v -= v_th                        # reset by subtraction
                    spikes[t, i] = 1.0               # emit a spike
                    if track_leak and count > 0:
                        leak += trace
                    trace = np.float32(1.0)
                    count += 1
                else:
                    spikes[t, i] = 0.0
            n_spikes[i] = count
            leak_sum[i] = leak
