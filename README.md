# Spiking Neural Network from scratch (NumPy)

A spiking convolutional network that learns MNIST and Fashion-MNIST, written
from first principles in NumPy: no PyTorch, no snnTorch, no GPU. Every neuron's
leak, integrate, fire and reset step is visible in plain code, and the gradient
used to train through non-differentiable spikes is derived and implemented by
hand.

This repo started in 2020 as a single 1,600-line script that could simulate a
spiking LeNet but never trained (backprop was left unfinished). That code is
kept unchanged in [`legacy/main.py`](legacy/main.py) as the "before". The
`snn/` package is the rewrite: about 750 lines, tested, and benchmarked
against both the original and a conventional network.

<!-- RESULTS_SUMMARY -->

## What a spiking neuron does

A leaky integrate-and-fire (LIF) neuron keeps a membrane potential `v`. Every
timestep ([`snn/layers.py`](snn/layers.py), `LIF._forward_numpy`):

```python
v *= decay                     # leak: potential decays toward 0 (decay = exp(-1/tau))
v += current[t]                # integrate: add this step's synaptic input
spike = v >= v_th              # fire: threshold crossed?
v -= spike * v_th              # reset by subtraction (keeps leftover charge)
```

Information is carried by *how many* spikes a neuron emits over `T` timesteps.
Images enter as Poisson spike trains: each pixel fires on each step with
probability equal to its brightness.

The same loop exists twice: once stepping a whole layer per timestep in NumPy,
and once written per neuron and compiled with Numba
([`snn/kernels.py`](snn/kernels.py)), parallel across neurons. A test checks
the two produce identical spikes.

## How it learns through spikes

A spike is a step function, so its derivative is zero almost everywhere and
ordinary backprop gets nothing. This repo uses the approach of
[Lee, Delbruck & Pfeiffer (2016)](https://doi.org/10.3389/fnins.2016.00508):

1. Every synaptic layer applies the same weights at every timestep, so the
   total current a neuron receives over the window is exactly
   `net = W @ a_prev`, where `a_prev` is the spike counts of the layer below.
2. Treat a neuron's spike count `a` as a function of `net`. An
   integrate-and-fire neuron that subtracts `v_th` per spike fires about
   `net / v_th` times, so `da/dnet ≈ 1/v_th`.
3. Correct for the leak, which loses charge between spikes:
   `da/dnet ≈ (1/v_th)(1 + ε)`, with `ε = -(1/γ) Σ_k (1/τ) exp(-(t_k - t_{k-1})/τ)`
   over the neuron's spike times.

So the forward pass simulates time step by step, and the backward pass runs
once per sample on time-summed counts. Gradients are checked against finite
differences in the tests.

**One fix the paper doesn't spell out.** A neuron can fire at most once per
step, so its count saturates at `T`. If saturated neurons still receive
gradient `1/v_th`, training keeps pushing them harder: within a few hundred
steps most neurons in the deeper layers fired on every step, and the network
stalled at about 70% on MNIST. Giving saturated neurons zero gradient fixed it.

## Results

<!-- RESULTS -->

## Layout

```
snn/
  layers.py     LIF neurons, Conv2D / Dense / AvgPool synapses, Dropout, the surrogate gradient
  kernels.py    the LIF loop compiled per neuron with Numba (optional)
  network.py    Sequential network, softmax readout, Adam, model zoo, synaptic-op counting
  data.py       MNIST / Fashion-MNIST loader and Poisson encoder
  train.py      training CLI
tests/          layer maths vs naive loops, finite-difference gradients, engine agreement
benchmarks/     throughput vs legacy, timestep sweep, plots
legacy/main.py  the original 2020 code, untouched
run_all.sh      reproduces every number in this README
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest                                   # ~1 s
python -m snn.train --dataset mnist --model snn --T 20 --epochs 10 --lr-drop 8
./run_all.sh && python benchmarks/make_plots.py   # everything (hours on a CPU)
```

Datasets download on first use into `data/`.

## Limitations, honestly

- **It's slow.** Simulating `T` timesteps makes a spiking net roughly `T`
  times the work of the equivalent ANN on a CPU, and nothing here is
  event-driven at the hardware level. The synaptic-op counts show what an
  event-driven chip *could* save; this code doesn't realise those savings.
- **Rate coding only.** Information is in spike counts, not spike timing. That
  is what makes the Lee gradient work, and also why `T` can't be tiny.
- **It is not state of the art.** Modern surrogate-gradient training with
  backprop through time reaches similar or better accuracy with fewer
  timesteps. The point of this repo is to show the mechanics clearly, not to
  beat PyTorch-based libraries.
