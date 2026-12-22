<div align="center">

# CyberSentinel — Adaptive Anomaly Detector

**Unsupervised network intrusion detection implementing AdaptiveECOS on CIC-IDS2017 with zero-leakage calibration**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-0A66C2?style=flat-square)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.9782-2E7D32?style=flat-square)](#benchmark-vs-isolationforest)
[![F1 Score](https://img.shields.io/badge/F1%20(p3.0)-0.923-2E7D32?style=flat-square)](#benchmark-vs-isolationforest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

[Overview](#overview) · [Architecture](#pipeline-architecture) · [Results](#evaluation-results) · [Quickstart](#quickstart) · [Inference](#inference-with-saved-artifact) · [Reference](#reference)

</div>

---

## Overview

CyberSentinel is a from-scratch implementation of **Adaptive Anomaly Detection with Evolving Connectionist Systems (`AdaptiveECOS`)** by *Yihua Liao, V. Rao Vemuri, & Alejandro Pasos*, engineered for high-dimensional network flow data (**CIC-IDS2017**) without using attack labels during training or scaling.

| Metric (`Tue–Fri`, 160K flows) | Value | Baseline (`IsolationForest`) |
| --- | ---: | ---: |
| **ROC-AUC** | **0.9782** | 0.9258 |
| **PR-AUC** | **0.9039** | 0.7801 |
| **F1 Score (`Monday p3.0`)** | **0.923** | 0.618 |
| **Recall (`42,258` attacks)** | **94.19%** | 48.19% |
| **False Positive Rate (`117,742` benign)** | **3.52%** | 2.76% |
| **Exported Artifact Size** | **34.1 KB** | — |

> **Evaluated strictly without data leakage:** Every scaler bound, feature filter, learned prototype node, and operating threshold is derived **exclusively from Monday benign traffic**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["CIC-IDS2017<br/>(Mon–Fri, 200K flows)"] --> B["Strided Temporal<br/>Sampling (40K / day)"]
    B --> C["CN-Aware Split<br/>(83 -> 77 features)"]
    C --> D["Monday Benign<br/>(40K flows)"]
    C --> E["Tue–Fri Eval Stream<br/>(117.7K benign / 42.3K attack)"]
    D --> F["RobustLogScaler<br/>(Inf cap · log1p · Median/IQR)"]
    F --> G["AdaptiveECOS fit_stream<br/>(148 normal nodes, Top-25 L1)"]
    F -. "frozen stats" .-> E
    G --> H["Threshold Calibration<br/>(Monday p3.0, th = 0.6238)"]
    G --> I["Vectorized float32<br/>Scoring (20.54s)"]
    E --> I
    H --> J["Evaluation & Exports<br/>(Results/ + Models/*.npz)"]
    I --> J
```

---

## Key Engineering Decisions

### 1. `Top-K` L1 Similarity via `np.partition`
In ~77-dimensional network flow vectors, an attack often spikes **5–25 features** while the remaining dimensions stay near benign norms. Standard Euclidean or RMS distance averages those spikes away. Scoring uses the mean of the **`K = 25` largest absolute deviations** computed in $O(D)$ time via `np.partition`:

$$\text{sim}(x, w) = \frac{1}{1 + \frac{1}{K} \sum_{j \in \text{Top-}K} |x_j - w_j|} \in (0, 1]$$

### 2. Zero-Leakage Feature Engineering (`RobustLogScaler`)
- **Drops non-behavioral identifiers & ephemeral ports**: `id`, `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Timestamp`, `Label`, `Attempted Category`.
- **Removes duplicate signals before `Top-K`**: Drops 3 exact collinear pairs (`|r| = 1.0` — `Fwd Segment Size Avg`, `Bwd Segment Size Avg`, `Average Packet Size`) plus 3 zero-variance flags on Monday (`Fwd URG Flags`, `Bwd URG Flags`, `URG Flag Count`), retaining **77 / 80** numeric features so identical metrics cannot double-count inside `Top-K`.
- **Safe `+/-Inf` capping**: Replaces infinite flow-rate values (`Flow Bytes/s`, `Flow Packets/s`) with **Monday's finite column min/max** instead of zeroing out extreme bursts.
- **Heavy-tail compression**: Signed `log1p` followed by Median/IQR scaling (with standard-deviation fallback) clipped to `[-10, 10]` in `float32`.

### 3. Honest Alignment with the Paper
In **Section 4**, Liao, Vemuri, & Pasos explicitly state that online promotion of uncertain clusters *assumes normal instances vastly outnumber anomalies*. On CIC-IDS2017, attack density spikes dramatically:

| Day | Total Flows | Benign | Attacks | Attack Share |
| --- | ---: | ---: | ---: | ---: |
| Monday | 40,000 | 40,000 | 0 | 0.00% |
| Tuesday | 40,000 | 39,112 | 888 | 2.22% |
| Wednesday | 40,000 | 25,732 | 14,268 | **35.67%** |
| Thursday | 40,000 | 31,925 | 8,075 | 20.19% |
| Friday | 40,000 | 20,973 | 19,027 | **47.57%** |

Because naive online promotion during Wednesday/Friday bursts would absorb attacks into `normal_nodes`, this pipeline freezes the learned prototype profile after the Monday benign warm-up and evaluates Tue–Fri against that baseline.

### 4. Vectorized `float32` Compute Optimization
Switching node weights and batch scoring (`batch_size=256`) from `float64` to cache-friendly `float32` reduced scoring time across 200K flows from **`62.49s` → `20.54s` (~3× faster)** with **`2.14s` fit time**.

---

## Evaluation Results

![ROC Curve, Precision-Recall Curve, and Similarity Distribution](Results/roc_pr_distribution.png)

### Benchmark vs. `IsolationForest`

Both models were trained **only on Monday benign traffic** and evaluated at the same unsupervised Monday tail (`p3.0`):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AdaptiveECOS (Top-25)** | **0.9782** | **0.9039** | **0.906** | **0.942** | **0.923** | 0.0352 | **39,801** | 4,141 | **2,457** |
| IsolationForest (Monday) | 0.9258 | 0.7801 | 0.863 | 0.482 | 0.618 | **0.0276** | 20,364 | **3,244** | 21,894 |

<div align="center">
  <img src="Results/confusion_matrix.png" alt="Confusion Matrix — AdaptiveECOS (Monday p3.0)" width="420"/>
</div>

### Hyperparameters

```python
VIGILANCE = 0.62          # Similarity threshold for matching a normal/uncertain node
LEARNING_RATE = 0.05      # Prototype weight adaptation step
N_WATCH = 1000            # Observation window before resolving an uncertain node
MIN_COUNT = 3             # Minimum hits within N_WATCH to promote to normal_nodes
TOP_K = 25                # Top-K largest |x - w| deviations averaged per comparison
MONDAY_PERCENTILE = 3.0   # Unsupervised threshold calibrated on Monday (th = 0.6238 ≈ VIGILANCE)
```

### Per-Attack Breakdown (`Monday p3.0`, `th = 0.6238`)

| Label | Total | Flagged | Detection Rate |
| --- | ---: | ---: | ---: |
| `BENIGN` *(False Positive Rate)* | 117,742 | 4,141 | 3.52% |
| `DDoS` | 7,000 | 7,000 | **100.00%** |
| `FTP-Patator` | 515 | 515 | **100.00%** |
| `DoS Slowloris` | 317 | 317 | **100.00%** |
| `Web Attack - Brute Force` | 9 | 9 | **100.00%** |
| `SSH-Patator - Attempted` | 2 | 2 | **100.00%** |
| `Heartbleed` | 2 | 2 | **100.00%** |
| `Web Attack - XSS` | 2 | 2 | **100.00%** |
| `Infiltration` | 1 | 1 | **100.00%** |
| `Infiltration - Portscan` | 7,833 | 7,808 | **99.68%** |
| `DoS Slowhttptest` | 137 | 136 | **99.27%** |
| `SSH-Patator` | 371 | 367 | **98.92%** |
| `DoS Hulk` | 12,759 | 12,442 | **97.52%** |
| `DoS GoldenEye` | 589 | 552 | **93.72%** |
| `DoS Slowloris - Attempted` | 146 | 134 | **91.78%** |
| `Portscan` | 11,709 | 10,427 | **89.05%** |
| `Botnet` | 47 | 31 | **65.96%** |
| `DoS Hulk - Attempted` | 36 | 7 | 19.44% |
| `DoS Slowhttptest - Attempted` | 275 | 48 | 17.45% |
| `Web Attack - XSS - Attempted` | 72 | 1 | 1.39% |
| `Botnet - Attempted` | 271 | 0 | 0.00% |
| `Web Attack - Brute Force - Attempted` | 151 | 0 | 0.00% |
| `DoS GoldenEye - Attempted` | 7 | 0 | 0.00% |
| `Infiltration - Attempted` | 3 | 0 | 0.00% |
| `Web Attack - SQL Injection - Attempted` | 2 | 0 | 0.00% |
| `Web Attack - SQL Injection` | 2 | 0 | 0.00% |

<details>
<summary><b>Unsupervised Threshold Sweep (Monday Percentiles)</b> — full table from <code>Results/threshold_sweep.csv</code></summary>

| Monday Pct | Threshold | TP | FP | FN | TN | FPR | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4 | 0.4579 | 4,940 | 540 | 37,318 | 117,202 | 0.0046 | 0.901 | 0.117 | 0.207 |
| 1.0 | 0.5322 | 15,808 | 1,255 | 26,450 | 116,487 | 0.0107 | 0.926 | 0.374 | 0.533 |
| 2.0 | 0.5927 | 27,554 | 2,727 | 14,704 | 115,015 | 0.0232 | 0.910 | 0.652 | 0.760 |
| **3.0** *(selected)* | **0.6238** | **39,801** | **4,141** | **2,457** | **113,601** | **0.0352** | **0.906** | **0.942** | **0.923** |
| 3.5 *(peak F1)* | 0.6356 | 41,157 | 4,864 | 1,101 | 112,878 | 0.0413 | 0.894 | 0.974 | **0.932** |
| 4.0 | 0.6437 | 41,375 | 5,525 | 883 | 112,217 | 0.0469 | 0.882 | 0.979 | 0.928 |
| 5.0 | 0.6567 | 41,444 | 6,795 | 814 | 110,947 | 0.0577 | 0.859 | 0.981 | 0.916 |
| 6.0 | 0.6660 | 41,469 | 7,948 | 789 | 109,794 | 0.0675 | 0.839 | 0.981 | 0.905 |
| 8.0 | 0.6809 | 41,580 | 10,474 | 678 | 107,268 | 0.0890 | 0.799 | 0.984 | 0.882 |

*`p3.0` (`th = 0.6238`) was chosen because it aligns directly with `VIGILANCE = 0.62` using only Monday data.*

</details>

<details>
<summary><b>Exploratory Data Analysis Plots</b></summary>

![Attack Distribution](Results/attack_distribution.png)

![Heavy-Tail Feature Skewness — Raw vs. Signed log1p](Results/skewness_log1p.png)

</details>

---

## Repository Structure

```text
Adaptive-Anomaly-Detector/
├── adaptive_ecos_cicids2017_end_to_end.ipynb   # EDA, preprocessing, training, evaluation & export
├── Models/
│   └── adaptive_ecos_cicids2017_artifacts.npz  # Learned nodes, scaler bounds & threshold (34.1 KB)
├── Results/
│   ├── attack_distribution.png
│   ├── skewness_log1p.png
│   ├── roc_pr_distribution.png
│   ├── confusion_matrix.png
│   ├── threshold_sweep.csv
│   ├── per_attack_breakdown.csv
│   └── model_comparison.csv
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

1. **Clone & install dependencies**
   ```bash
   git clone https://github.com/harshitttiwari/Adaptive-Anomaly-Detector.git
   cd Adaptive-Anomaly-Detector
   pip install -r requirements.txt
   ```

2. **Download CIC-IDS2017** *(excluded from Git via `.gitignore`)*  
   Place the daily CSV files in:
   ```text
   Datasets/CIC-IDS2017/
   ├── CICIDS2017_Monday.csv
   ├── CICIDS2017_Tuesday.csv
   ├── CICIDS2017_Wednesday.csv
   ├── CICIDS2017_Thursday.csv
   └── CICIDS2017_Friday.csv
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook adaptive_ecos_cicids2017_end_to_end.ipynb
   ```
   Set `MAX_ROWS_PER_DAY = None` in Cell 1 to evaluate on the full dataset instead of the default `40,000` rows/day uniform sample.

---

## Inference with Saved Artifact

```python
import numpy as np

def score_flows(X_raw_80, artifact_path="Models/adaptive_ecos_cicids2017_artifacts.npz", batch_size=256):
    """Score raw 80-column numeric flow vectors (matching CIC-IDS2017 feature order minus DROP_COLS)."""
    art = np.load(artifact_path, allow_pickle=True)
    W = art["normal_weights"]                       # (148, 77), float32
    keep_mask = art["keep_mask"]                    # (80,), bool
    inf_lo, inf_hi = art["inf_lo"], art["inf_hi"]   # (80,), float64
    center, scale = art["center"], art["scale"]     # (77,), float64
    clip_val = float(art["clip_val"][0])
    k = int(art["top_k"][0])
    threshold = float(art["threshold"][0])

    # Cap +/-Inf with Monday finite bounds, apply signed log1p + robust scaling
    X = np.where(np.isposinf(X_raw_80), inf_hi, np.where(np.isneginf(X_raw_80), inf_lo, X_raw_80))
    X = np.nan_to_num(X, nan=0.0)
    X = (np.sign(X) * np.log1p(np.abs(X)))[:, keep_mask]
    X = np.clip((X - center) / scale, -clip_val, clip_val).astype(np.float32)

    # Vectorized Top-K L1 similarity
    d = X.shape[1]
    sims = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), batch_size):
        e = min(s + batch_size, len(X))
        diffs = np.abs(X[s:e, None, :] - W[None, :, :])
        topk_dists = np.partition(diffs, d - k, axis=2)[:, :, -k:].mean(axis=2)
        sims[s:e] = (1.0 / (1.0 + topk_dists)).max(axis=1)

    is_attack = (sims < threshold).astype(int)
    return is_attack, sims
```

---

## Limitations & Future Work

- **Subtle / incomplete flows**: Most `- Attempted` attack labels (e.g., `Botnet - Attempted`, `Web Attack - Brute Force - Attempted`) closely mirror benign traffic and remain hard for unsupervised distance models.
- **Full-dataset evaluation**: Current benchmarks use `200K` uniformly sampled flows (`40K`/day); scaling to all rows and measuring real-time flow throughput is a natural next step.
- **Safe online adaptation**: Adding a rate-limited / confidence-gated update rule to safely handle benign Tue–Fri concept drift without promoting attack bursts.
- **Cross-dataset generalization**: Benchmarking the exported prototype model on `CIC-DDoS2019` and `CSE-CIC-IDS2018`.

---

## Reference

Liao, Y., Vemuri, V. R., & Pasos, A. *A General Framework for Adaptive Anomaly Detection with Evolving Connectionist Systems.* University of California, Davis.

## License

Released under the [MIT License](LICENSE) — © 2026 [Harshit Tiwari](https://github.com/harshitttiwari).
