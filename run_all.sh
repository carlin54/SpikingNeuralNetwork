#!/usr/bin/env bash
# Full experiment pipeline. Runs sequentially to stay within memory on a shared box.
set -x
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p results logs
for ds in mnist fashion; do
  $PY -m snn.train --dataset $ds --model ann --epochs 10 --lr-drop 8 --out results/ann_$ds.json > logs/ann_$ds.log 2>&1
  $PY -m snn.train --dataset $ds --model snn --T 20 --epochs 10 --lr-drop 8 --out results/snn_$ds.json --save results/snn_$ds.npz > logs/snn_$ds.log 2>&1
  $PY benchmarks/sweep_timesteps.py results/snn_$ds.npz --dataset $ds > logs/sweep_$ds.log 2>&1
done
$PY benchmarks/bench_throughput.py > logs/throughput.log 2>&1
