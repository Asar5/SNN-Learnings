# SNN Learnings

Small exercises from a self-directed course on spiking neural networks (SNNs), built from scratch in NumPy and then with [snnTorch](https://snntorch.readthedocs.io/). They cover the basics I used later for spiking actors in deep reinforcement learning: neuron dynamics, spike encoding, ANN-to-SNN conversion, and reward-modulated local learning.

## Scripts

| Script | What it does |
|---|---|
| `M3-plot-LIF.py` | Simulates one leaky integrate-and-fire (LIF) neuron in NumPy, plots its membrane potential and spikes, and sweeps the input current to confirm the threshold current θ(1−β). |
| `M4-encode-inputs.py` | Encodes a sine wave as spikes and decodes it back, using rate, delta, and population coding (Gaussian receptive fields, centre-of-mass decoding). |
| `M5-Ann-to-Snn.py` | Trains a 784-256-10 ReLU network on MNIST, then converts it to a spiking network (max-activation weight normalisation, no biases, soft reset, no leak). It reports accuracy against the number of time steps T. |
| `M6-rstdp-bandit.py` | Learns a two-armed bandit with two LIF neurons and reward-modulated STDP (R-STDP): eligibility traces, a running reward baseline, and a 5-trial reward delay. |

## Results

**ANN-to-SNN conversion (MNIST).** The ANN reaches 97.67% test accuracy. The converted SNN matches it at T = 16 and slightly exceeds it from T = 32:

| T (time steps) | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| SNN accuracy (%) | 9.8 | 8.7 | 65.0 | 95.9 | 97.6 | 97.7 | 97.8 | 97.7 | 97.7 |

At T = 1–2 the SNN is at chance level. The weights are scaled down by the largest hidden activation (λ ≈ 12.1), so the hidden neurons need several steps to charge up to threshold before they spike.

**LIF threshold current.** With β = 0.2 and θ = 1, theory predicts that spiking starts at θ(1−β) = 0.80. In the sweep, the first current that spikes is 0.805.

![LIF membrane potential and spikes](results/lif_trace.png)
![Spike count vs input current](results/lif_current_sweep.png)

**R-STDP bandit.** With payout probabilities 0.2 and 0.8 and rewards arriving 5 trials late, the agent picks the better arm about 98% of the time over the last 300 of 1000 trials.

## How to run

```bash
pip install -r requirements.txt
python M3-plot-LIF.py      # also saves the two plots to results/
python M4-encode-inputs.py
python M5-Ann-to-Snn.py     # downloads MNIST to data/ on first run, takes a few minutes on CPU
python M6-rstdp-bandit.py
```
