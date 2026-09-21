# LISA-Baseline

Arbitrary-scale speech super-resolution with **LISA** (*Local Implicit representation for Super-resolution of Arbitrary scale*): four small models (8, 12 and 24 kHz input) trained on VCTK and compared with plain sinc interpolation using LSD and ViSQOL.

[Overview](#overview) · [Repository](#repository) · [Method](#method) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [Results](#results) 

---

## Overview

| | |
|---|---|
| Task | Upsample a waveform by any factor inside the trained range (1.5×, 3×, 6×, …) with a single network |
| Model | LISA, 72,193 parameters (≈ 0.29 MB) |
| Runs | 4 models (8 kHz input ×2, 12 kHz, 24 kHz), 50 epochs each |
| Train / val | VCTK, 8,192 / 2,048 clips of 0.6 s at 48 kHz |
| Test | 150 full-length VCTK utterances at 48 kHz |
| Metrics | LSD (lower is better); ViSQOL MOS-LQO in speech mode (16 kHz) and audio mode (48 kHz) (higher is better) |
| Baseline | `torchaudio` band-limited sinc resampling of the same LR input |

### Headline results

`best_loss` checkpoints, mean over 150 files, shown as **LISA / baseline**:

| Output | Model | Scale | LSD ↓ | ViSQOL audio ↑ | ViSQOL speech ↑ |
|---|---|---|---|---|---|
| 12 kHz | 8k-24k (a) | 1.5× | 0.794 / 1.632 | 4.46 / 4.40 | 3.87 / 3.89 |
|  | 8k-48k | 1.5× | 0.653 / 1.632 | 4.52 / 4.40 | 4.15 / 3.89 |
| 24 kHz | 12k | 2× | 0.812 / 2.532 | 3.80 / 3.02 | 4.19 / 4.29 |
|  | 8k-24k (a) | 3× | 0.932 / 3.370 | 3.49 / 2.98 | 3.59 / 3.77 |
|  | 8k-48k | 3× | 0.939 / 3.370 | 3.58 / 2.98 | 3.84 / 3.77 |
| 48 kHz | 24k | 2× | 0.870 / 2.892 | 3.72 / 3.05 | 4.48 / 4.50 |
|  | 12k | 4× | 1.156 / 4.044 | 2.95 / 2.10 | 4.26 / 4.29 |
|  | 8k-24k (a) | 6× | 1.485 / 4.428 | 2.44 / 2.09 | 3.60 / 3.77 |
|  | 8k-48k | 6× | 1.528 / 4.428 | 2.54 / 2.09 | 3.85 / 3.77 |

(a) trained with `high_sr=24000` on 48 kHz clips. Std per cell: see [Results](#results).

### Takeaways

| # | Finding | Evidence |
|---|---|---|
| 1 | LISA beats plain interpolation on LSD in all 9 tests | LSD lower by 51 – 72 % (24k → 48 kHz: 0.870 vs 2.892) |
| 2 | ViSQOL audio is higher in all 9 tests | +0.06 to +0.85; smallest for 8 → 12 kHz, largest for 12 → 48 kHz |
| 3 | ViSQOL speech does not separate LISA from interpolation for 12k / 24k inputs | difference -0.10 to -0.02 (std ≈ 0.2); 8k-48k +0.07 to +0.26; 8k-24k -0.18 to -0.02 |
| 4 | Scores drop as more spectrum has to be synthesised | 48 kHz output (24k → 12k → 8k input): LSD 0.870 → 1.156 → 1.485 – 1.528; ViSQOL audio 3.72 → 2.95 → 2.44 – 2.54 |
| 5 | 8k-48k is better than 8k-24k in ViSQOL at every output rate | audio +0.06 to +0.10, speech +0.25 to +0.28; LSD is mixed |
| 6 | Use `best_loss`; avoid `best_lsd` for 8k-48k | 8k-48k `best_lsd` (epoch 2): LSD 1.237 vs 0.939 at 3×; other models: checkpoints within noise except 12k `best_snr` at 4× |

---

## Repository

```
LISA-Baseline/
├── LISA-8k/
│   ├── 8k-val-24k/   LISA-8k-24k.ipynb  + LISA-8k-24k-res/  (8k-24k_best_{loss,lsd,snr}.pth, 8k-24k_training_history.csv)
│   └── 8k-val-48k/   LISA-8k-48k.ipynb  + LISA-8k-48k-res/  (8k-48k_best_{loss,lsd,snr}.pth, 8k-48k_training_history.csv)
├── LISA-12k/         LISA-12k.ipynb     + LISA-12K-res/     (12k_best_{loss,lsd,snr}.pth, 12k_training_history.csv)
├── LISA-24k/         LISA-24k.ipynb     + LISA-24k-res/     (24k_best_{loss,lsd,snr}.pth, 24k_training_history.csv)
├── images/           24k.png  12k.png  8k-24k.png  8k-48k.png
├── test-results.ipynb  (LISA evaluation + baseline evaluation)
└── README.md
```

| File | Content |
|---|---|
| `*_best_loss / _best_lsd / _best_snr.pth` | checkpoint with the lowest val loss / lowest val LSD / highest val SNR (≈ 0.9 MB each; keys `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `metric`) |
| `*_training_history.csv` | `epoch, train_loss, val_loss, val_lsd, val_snr, learning_rate, best_val_loss, best_lsd, best_snr` (learning rate logged after the scheduler step) |

---

## Method

| Part | Detail |
|---|---|
| Idea | Output sample `j` sits at time `t = j/s` (LR-sample units). Take `i = round(t)`, offset `δ = t − i`, decode `(δ, z[i−1], z[i], z[i+1])` into the sample amplitude. Output length `int(L·s)` |
| Encoder | `Conv1d` 1→16 (k7), 16→32 (k3), 32→64 (k3), 64→32 (k1), ReLU between; 32-d code per LR sample; receptive field 11 |
| Decoder | MLP 97→128→128→128→128→1, ReLU (97 = 1 offset + 3 × 32 codes) |
| Parameters | encoder 9,984 + decoder 62,209 = 72,193 |
| Training trick | anchor jitter: `t + N(0, 0.4²)` before rounding (training only) |
| Training pairs | `LR = resample(HR, high_sr → low_sr)`; `target = resample(HR, high_sr → low_sr·s)`; `s` random per batch on a 0.01 grid |
| Loss | `1 × MSSL + 80 × L1` |



---

## Data

| Split | Source (Kaggle) | Clips | Length | Format |
|---|---|---|---|---|
| train | `quphine/lisa-48k-vctk` → `VCTK-LISA-48K/train/hr` | 8,192 | 0.6 s (28,800 samples) | 48 kHz mono |
| val | `quphine/lisa-48k-vctk` → `VCTK-LISA-48K/val/hr` | 2,048 | 0.6 s (28,800 samples) | 48 kHz mono |
| test | `quphine/test-lisa-vctk-150` → `test-set` | 150 | full utterance | 48 kHz |

Source corpus: [CSTR VCTK](https://doi.org/10.7488/ds/2645).

---

## Training

| Setting | Value |
|---|---|
| Epochs / batch | 50 / 8 clips (1,024 steps per epoch) |
| Optimizer | Adam, lr 1e-3 |
| Schedule | `StepLR(10, 0.5)`: 1e-3 (epochs 1–10) → 5e-4 → 2.5e-4 → 1.25e-4 → 6.25e-5 (epochs 41–50) |
| Gradient clipping | max-norm 1.0 |
| Hardware / precision | 2 GPUs (`DataParallel`, Kaggle), fp32 |
| Seed | not set, single run per model |
| Checkpoints | saved whenever the val metric improves: `best_loss`, `best_lsd`, `best_snr` |

| Run | Folder | Input | `high_sr` | Train scales | Val scale (val output) |
|---|---|---|---|---|---|
| 24k | `LISA-24k` | 24 kHz | 48000 | 1 – 2 | 2 (48 kHz) |
| 12k | `LISA-12k` | 12 kHz | 48000 | 1 – 4 | 4 (48 kHz) |
| 8k-48k | `LISA-8k/8k-val-48k` | 8 kHz | 48000 | 1 – 3 | 6 (b) (48 kHz) |
| 8k-24k (a) | `LISA-8k/8k-val-24k` | 8 kHz | 24000 (a) | 1 – 3 | 3 (24 kHz nominal) |

(a) trained with `high_sr=24000` on 48 kHz clips. (b) outside the training range.

### Training results

| Model | Best val LSD (epoch) | Best val loss (epoch) | Best val SNR (epoch) | Epoch 50: loss / LSD / SNR | Note |
|---|---|---|---|---|---|
| 24k | 0.8504 (37) | 1.3385 (45) | 29.58 dB (46) | 1.3578 / 0.8619 / 29.09 | Converged (val loss -0.001/epoch over last 10) |
| 12k | 1.1216 (49) | 2.1700 (49) | 24.13 dB (37) | 2.1964 / 1.1361 / 24.04 | Still improving (val loss -0.010/epoch over last 10) |
| 8k-24k (a) | 0.8835 (49) | 1.6375 (49) | 26.03 dB (44) | 1.6550 / 0.8915 / 25.63 | Still improving (val loss -0.006/epoch over last 10) |
| 8k-48k | 1.4563 (2) | 3.0133 (50) | 21.34 dB (46) | 3.0133 / 1.4756 / 20.93 | Val LSD not monotone: min at epoch 2, peak 1.628 at epoch 16; val scale outside training range (b) |

Validation always uses the largest scale, while training averages over random scales, so val loss sits above train loss (not overfitting). Values are not comparable between runs.

**24k**
![24k training history](images/24k.png)

**12k**
![12k training history](images/12k.png)

**8k-24k (a)**
![8k-24k training history](images/8k-24k.png)

**8k-48k**
![8k-48k training history](images/8k-48k.png)

---

## Evaluation

| Item | Definition |
|---|---|
| Procedure | per file: `LR = resample(x48k → R)`, `ref = resample(x48k → T)`, `pred = LISA(LR, scale = T/R)` cropped to the length of `ref` |
| LSD | STFT `n_fft` 512, Hann, hop 128; per frame RMS over bins of the `log10(\|X\|² + 1e-10)` difference, averaged over frames and files. Unit: log10 power (× 10 = dB) |
| ViSQOL speech | `visqol-python` 3.5.0 (`[all]`), both signals resampled to 16 kHz, MOS-LQO 1 – 5 |
| ViSQOL audio | same, both signals resampled to 48 kHz |
| Baseline | `torchaudio.functional.resample` (default `sinc_interp_hann`) from the LR input to the output rate |
| ± | standard deviation across the 150 files (spread, not an error bar on the mean) |
| Checkpoints | `best_lsd`, `best_loss`, `best_snr`; identical weights are evaluated once |

| Input rate | Output rates tested (scale) |
|---|---|
| 8 kHz | 12 kHz (1.5×), 24 kHz (3×), 48 kHz (6×) |
| 12 kHz | 24 kHz (2×), 48 kHz (4×) |
| 24 kHz | 48 kHz (2×) |

LSD and ViSQOL are only comparable **at the same output rate**.

---

## Results

Mean ± std over 150 files.

### Baseline (sinc resampling)

| Test | LSD ↓ | ViSQOL speech ↑ | ViSQOL audio ↑ |
|---|---|---|---|
| 8k → 12k (1.5×) | 1.632 ± 0.106 | 3.89 ± 0.35 | 4.40 ± 0.12 |
| 8k → 24k (3×) | 3.370 ± 0.233 | 3.77 ± 0.35 | 2.98 ± 0.36 |
| 8k → 48k (6×) | 4.428 ± 0.255 | 3.77 ± 0.35 | 2.09 ± 0.34 |
| 12k → 24k (2×) | 2.532 ± 0.162 | 4.29 ± 0.22 | 3.02 ± 0.35 |
| 12k → 48k (4×) | 4.044 ± 0.219 | 4.29 ± 0.22 | 2.10 ± 0.35 |
| 24k → 48k (2×) | 2.892 ± 0.120 | 4.50 ± 0.18 | 3.05 ± 0.23 |

### LISA

Bold = best LISA checkpoint at the displayed precision (ties all bold). (c) identical weights to `best_lsd`, evaluated once.

**24k model**

| Test | Checkpoint | Epoch | LSD ↓ | ViSQOL speech ↑ | ViSQOL audio ↑ |
|---|---|---|---|---|---|
| 24k → 48k (2×) | `best_lsd` | 37 | **0.869 ± 0.053** | **4.48 ± 0.18** | **3.72 ± 0.19** |
|  | `best_loss` | 45 | 0.870 ± 0.053 | **4.48 ± 0.18** | **3.72 ± 0.19** |
|  | `best_snr` | 46 | 0.908 ± 0.059 | **4.48 ± 0.18** | 3.68 ± 0.20 |

**12k model**

| Test | Checkpoint | Epoch | LSD ↓ | ViSQOL speech ↑ | ViSQOL audio ↑ |
|---|---|---|---|---|---|
| 12k → 24k (2×) | `best_lsd` | 49 | **0.812 ± 0.032** | **4.19 ± 0.23** | **3.80 ± 0.22** |
|  | `best_loss` (c) | 49 | **0.812 ± 0.032** | **4.19 ± 0.23** | **3.80 ± 0.22** |
|  | `best_snr` | 37 | 0.831 ± 0.037 | **4.19 ± 0.23** | 3.79 ± 0.22 |
| 12k → 48k (4×) | `best_lsd` | 49 | **1.156 ± 0.084** | **4.26 ± 0.22** | **2.95 ± 0.30** |
|  | `best_loss` (c) | 49 | **1.156 ± 0.084** | **4.26 ± 0.22** | **2.95 ± 0.30** |
|  | `best_snr` | 37 | 1.246 ± 0.102 | **4.26 ± 0.22** | 2.90 ± 0.31 |

**8k-24k model (a)**

| Test | Checkpoint | Epoch | LSD ↓ | ViSQOL speech ↑ | ViSQOL audio ↑ |
|---|---|---|---|---|---|
| 8k → 12k (1.5×) | `best_lsd` | 49 | 0.794 ± 0.059 | 3.87 ± 0.38 | 4.46 ± 0.08 |
|  | `best_loss` (c) | 49 | 0.794 ± 0.059 | 3.87 ± 0.38 | 4.46 ± 0.08 |
|  | `best_snr` | 44 | **0.752 ± 0.055** | **3.97 ± 0.37** | **4.47 ± 0.08** |
| 8k → 24k (3×) | `best_lsd` | 49 | 0.932 ± 0.071 | 3.59 ± 0.42 | **3.49 ± 0.26** |
|  | `best_loss` (c) | 49 | 0.932 ± 0.071 | 3.59 ± 0.42 | **3.49 ± 0.26** |
|  | `best_snr` | 44 | **0.927 ± 0.070** | **3.63 ± 0.43** | **3.49 ± 0.27** |
| 8k → 48k (6×) | `best_lsd` | 49 | **1.485 ± 0.107** | 3.60 ± 0.42 | 2.44 ± 0.34 |
|  | `best_loss` (c) | 49 | **1.485 ± 0.107** | 3.60 ± 0.42 | 2.44 ± 0.34 |
|  | `best_snr` | 44 | 1.510 ± 0.112 | **3.64 ± 0.43** | **2.45 ± 0.35** |

**8k-48k model**

| Test | Checkpoint | Epoch | LSD ↓ | ViSQOL speech ↑ | ViSQOL audio ↑ |
|---|---|---|---|---|---|
| 8k → 12k (1.5×) | `best_lsd` | 2 | 0.838 ± 0.046 | 3.73 ± 0.38 | 4.42 ± 0.09 |
|  | `best_loss` | 50 | 0.653 ± 0.036 | 4.15 ± 0.31 | **4.52 ± 0.08** |
|  | `best_snr` | 46 | **0.649 ± 0.035** | **4.16 ± 0.32** | **4.52 ± 0.08** |
| 8k → 24k (3×) | `best_lsd` | 2 | 1.237 ± 0.080 | 3.41 ± 0.37 | 3.36 ± 0.29 |
|  | `best_loss` | 50 | **0.939 ± 0.060** | 3.84 ± 0.43 | **3.58 ± 0.28** |
|  | `best_snr` | 46 | 0.948 ± 0.062 | **3.85 ± 0.43** | 3.57 ± 0.28 |
| 8k → 48k (6×) | `best_lsd` | 2 | **1.501 ± 0.128** | 3.42 ± 0.38 | 2.48 ± 0.33 |
|  | `best_loss` | 50 | 1.528 ± 0.126 | 3.85 ± 0.43 | **2.54 ± 0.34** |
|  | `best_snr` | 46 | 1.558 ± 0.131 | **3.86 ± 0.43** | 2.53 ± 0.34 |

---

