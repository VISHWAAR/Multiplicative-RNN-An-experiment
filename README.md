# Vanilla RNN vs. Multiplicative RNN
### Sequence Regression on a Sine Wave

An experimental comparison of two recurrent architectures — one using standard additive fusion, one using element-wise multiplicative fusion with learnable stabilizers — evaluated on a next-step sine wave prediction task.

---

## Motivation

A Vanilla RNN updates its hidden state as:

```
h_t = tanh(W_x · x_t + W_h · h_{t-1} + b)
```

The input and recurrent branches are combined through **addition**. This raised a question: could **multiplication** offer a different way for the network to integrate information across timesteps?

The proposed Multiplicative RNN uses:

```
h_t = tanh( [s1 ⊙ tanh(W_x · x_t)] ⊙ [s2 ⊙ tanh(W_h · h_{t-1}) + b] )
```

Where `s1` and `s2` are independent, **learnable stabilizer vectors** that scale the input and recurrent branches respectively, before the element-wise product is taken.

> The experiment ultimately challenged the original reasoning: a network does not recover individual contributions from their sum. It learns through backpropagation. The real question became — can multiplicative interactions provide a useful **inductive bias** for certain temporal relationships?

---

## Architecture Details

| Component | Vanilla RNN | Multiplicative RNN |
|---|---|---|
| Fusion operation | Addition (`+`) | Element-wise multiply (`⊙`) |
| Stabilizers | None | `s1` (input), `s2` (recurrent) |
| Trainable parameters | 1,153 | 3,169 |
| Non-linearity | `tanh` | `tanh` (applied per branch + outer) |

---

## Task

- **Dataset:** Windowed subsequences sampled from a noisy sine wave (`noise_std = 0.05`)
- **Input:** Sequence of 50 time steps (`SEQ_LEN = 50`)
- **Target:** The next time step value (`PRED_HORIZON = 1`)
- **Split:** 1,600 training samples / 400 validation samples

---

## Experimental Setup

| Hyperparameter | Value |
|---|---|
| Hidden size | 32 |
| Batch size | 64 |
| Epochs | 150 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Minimum LR | 1e-6 |
| Random seed | 42 |
| Device | CUDA (if available) |

Both models were trained under **identical conditions**.

---

## Results

| Metric | Vanilla RNN | Multiplicative RNN |
|---|---|---|
| Trainable Parameters | **1,153** | 3,169 |
| Final Train MSE | **0.003119** | 0.003677 |
| Final Val MSE | **0.003604** | 0.004128 |
| Best Val MSE | **0.003578** | 0.004119 |
| Val RMSE | **0.060035** | 0.064253 |
| Val MAE | **0.047245** | 0.051391 |

The Vanilla RNN converged more effectively on this task, achieving lower validation error with 2.7× fewer parameters.

---

## Notebook Structure

| Section | Description |
|---|---|
| 1. Imports & Reproducibility | Dependencies, seed setting, device selection |
| 2. Hyperparameters | Centralised config for data, model, and training |
| 3. Dataset | `SineWaveDataset` class, train/val split, DataLoader setup |
| 4. *(Model definitions)* | `VanillaRNNCell`, `MultiplicativeRNNCell`, wrapper models |
| 5–9. *(Training & Evaluation)* | Training loops, loss curves, prediction plots |
| 10. Summary Table | Side-by-side metric comparison |
| 11. Stabilizer Inspection | Visualisation of learned `s1` and `s2` vectors |

---

## Key Finding

The initial experiment did not establish an advantage for the multiplicative architecture on this task. However, the more interesting outcome was the shift in the research question itself:

- **Before:** Is multiplication better at preserving information than addition?
- **After:** Under what conditions can multiplicative interactions provide a useful inductive bias?

Addition and multiplication are fundamentally different ways of combining representations. The mathematical form of an equation is not sufficient to declare one superior. What matters is how each architecture interacts with the optimization landscape, initialization, and the structural properties of the task.

**The investigation is ongoing** — covering optimization behaviour, initialization sensitivity, and tasks where element-wise multiplicative fusion might provide a genuine advantage.

---

## Requirements

```
torch
numpy
matplotlib
```

Install with:

```bash
pip install torch numpy matplotlib
```

---

## Usage

Open the notebook in Jupyter or Kaggle and run all cells in order. The notebook is self-contained — data is generated synthetically; no external datasets are required.

```bash
jupyter notebook multiplicative-rnn.ipynb
```

---

## Citation / Reference

If you build on this experiment, please link back to the original notebook or this repository.

---

*Part of an ongoing research exploration into recurrent architecture design.*
