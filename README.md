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

| | MNIST | Fashion-MNIST |
|---|---|---|
| Spiking LeNet-5, T=20 | **98.92%** | **85.83%** |
| Same network as a ReLU ANN | 99.49% | 91.63% |
| Gap | 0.57 pts | 5.80 pts |

Inference is about **260× faster** than the 2020 code (218 vs 0.84 images/s at
T=20), and unlike the 2020 code it trains.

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

All numbers come from `run_all.sh`: one seed, 10 epochs, Adam (lr 1e-3,
dropped ×0.1 at epoch 8), batch 64, dropout 0.2, Poisson input, τ=20 steps.
The spiking net and the ANN share the topology
28×28-20C5-P2-50C5-P2-200-10 (187,500 weights); the ANN swaps each LIF layer
for ReLU and runs one analog step. Hardware: AMD Ryzen 9 5950X (16 cores),
WSL2, CPU only. **The machine was shared with other heavy jobs throughout**
(1-minute load average 20 to 60 on 32 threads), so wall-clock times are
pessimistic and noisy; accuracies are unaffected.

### Accuracy vs a conventional network

![Test accuracy per epoch](docs/img/training_curves.png)

On MNIST the spiking net lands within 0.6 points of the ANN. On
Fashion-MNIST the gap is 5.8 points, which is the more honest picture: rate
coding with 20 noisy Poisson samples per pixel throws away the fine texture
that separates shirts from T-shirts and pullovers from coats. Training is also
slow: each spiking epoch took 7 to 60 minutes here versus 1 to 4 for the ANN.

### Accuracy vs simulation length

![Accuracy vs timesteps](docs/img/accuracy_vs_timesteps.png)

The network was trained at T=20 but can be run for any number of steps. This
is the one real knob a spiking net gives you: answer early with less
confidence, or wait. On MNIST it already scores 97.5% after 4 steps and 98.7%
after 10; past 20 steps there is almost nothing left to gain.

### Spike sparsity and synaptic operations

![Firing rate per layer](docs/img/firing_rates.png)

![Synaptic operations vs ANN MACs](docs/img/synaptic_ops.png)

The pitch for spiking nets is that an event-driven chip only does work when a
spike arrives, and that work is an accumulate rather than a multiply-accumulate.
The blunt result: **this network is not sparse enough for that to win at T=20.**
The deeper layers fire on 65 to 70% of steps, so a full T=20 pass costs 11.4M
accumulates per MNIST image against 2.05M MACs for the ANN, 5.6× more
operations. An accumulate is roughly 5× cheaper than a multiply-accumulate in
silicon, so at T=20 that is about break-even. The case improves at short
windows: at T=4 the spiking net uses 1.9M accumulates (fewer operations than
the ANN, all of them cheaper) for 97.5% on MNIST. Training for sparsity
(a spike-count penalty) is the obvious next step and is not done here.

### Speed vs the 2020 code

![Throughput](docs/img/throughput.png)

| Implementation | T=10 infer | T=20 infer | T=20 train |
|---|---|---|---|
| legacy (2020) | 1.7 /s | 0.84 /s | cannot train |
| rewrite, NumPy | 385 /s | 218 /s | 167 /s |
| rewrite, Numba | 274 /s | 209 /s | 141 /s |

The rewrite is two to three orders of magnitude faster because the 2020 code
looped over every neuron and every kernel position in Python; the rewrite
turns each convolution into one matrix multiply over all timesteps and
samples at once, and only the neuron update loops over time. The
Numba kernel was meant to be faster still and **isn't**: the LIF update is
memory-bound and only about a fifth of a training step
(`benchmarks/profile_layers.py`); the two convolutions and the backward pass
take most of the rest.
It stays because it shows the neuron loop written the textbook way, and a
test pins it to the NumPy version.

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
