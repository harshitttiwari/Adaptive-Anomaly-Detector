# CyberSentinel — AdaptiveECOS on CIC-IDS2017

Unsupervised network intrusion detection implementing **Adaptive Anomaly Detection with Evolving Connectionist Systems (AdaptiveECOS)** by *Yihua Liao, V. Rao Vemuri, & Alejandro Pasos*, evaluated on the **CIC-IDS2017** dataset with zero-leakage Monday baseline calibration.

---

## Key Highlights

- **From-scratch `AdaptiveECOS` implementation**: `PatternNode` + one-pass evolving prototype clustering with `vigilance`, `learning_rate`, `n_watch`, and `min_count`.
- **High-dimensional `Top-K` L1 similarity**: Uses `np.partition` ($O(D)$) over the `K=25` largest feature deviations instead of Euclidean/RMS distance, preventing attack spikes from being diluted across 77 flow features.
- **Leak-free preprocessing (`RobustLogScaler`)**: Drops identifiers, ephemeral `Src Port`, 3 zero-variance flags, and 3 exact duplicate features (`|r| = 1.0`, **83 → 77 features**); caps `+/-Inf` with Monday finite bounds; applies signed `log1p` + Median/IQR scaling fitted **strictly on Monday benign traffic**.
- **Vectorized `float32` scoring**: Evaluates 200K flows against 148 learned normal nodes in **20.54s** (`batch_size=256`).
- **Compact artifact export**: Saves learned prototype weights, scaler stats, and threshold into a **34.1 KB** compressed `.npz` file.

> **Design Note (vs. the original paper):** Per Section 4 of Liao, Vemuri, & Pasos, online promotion assumes normal instances vastly outnumber anomalies. Because CIC-IDS2017 Wednesday (`35.67%`) and Friday (`47.57%`) contain dense attack bursts, `normal_nodes` are frozen after the Monday benign warm-up to prevent poisoning the normal profile.

---

## Results (200K Uniformly Sampled Flows — 40K/Day)

Evaluated on **160,000 Tue–Fri flows** (`117,742` benign, `42,258` attacks) at an unsupervised operating point calibrated strictly on the Monday benign tail (`p3.0`, threshold `0.6238` ≈ `VIGILANCE = 0.62`):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AdaptiveECOS (Top-25, `p3.0`)** | **0.9782** | **0.9039** | **0.906** | **0.942** | **0.923** | 0.0352 |
| IsolationForest (Monday, `p3.0`) | 0.9258 | 0.7801 | 0.863 | 0.482 | 0.618 | **0.0276** |

- **Learned normal nodes**: `148` | **Fit time**: `2.14s` | **Score time**: `20.54s` (`float32`, `batch_size=256`).
- **Peak F1 in sweep**: `0.932` at `p3.5` (`Precision=0.894`, `Recall=0.974`, `FPR=0.0413`).

### Per-Attack Detection Summary (`p3.0`, `th=0.624`)

| Attack Class | Total | Flagged | Detection Rate |
| --- | ---: | ---: | ---: |
| `DDoS` | 7,000 | 7,000 | **100.00%** |
| `FTP-Patator` | 515 | 515 | **100.00%** |
| `DoS Slowloris` | 317 | 317 | **100.00%** |
| `Web Attack - Brute Force` | 9 | 9 | **100.00%** |
| `Heartbleed` / `Web Attack - XSS` / `Infiltration` | 5 | 5 | **100.00%** |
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
| `Web Attack - SQL Injection` (incl. Attempted) | 4 | 0 | 0.00% |

*Subtle/incomplete `- Attempted` flows closely resemble normal traffic and remain the main limitation.*

---

## Repository Structure

```text
CyberSentinel/
├── adaptive_ecos_cicids2017_end_to_end.ipynb   # Full EDA, preprocessing, training, evaluation & plots
├── Models/
│   └── adaptive_ecos_cicids2017_artifacts.npz  # Exported weights, scaler bounds, feature names & threshold (34.1 KB)
├── Results/                                    # Saved plots (PNG) and evaluation CSV tables
│   ├── attack_distribution.png
│   ├── skewness_log1p.png
│   ├── roc_pr_distribution.png
│   ├── confusion_matrix.png
│   ├── threshold_sweep.csv
│   ├── per_attack_breakdown.csv
│   └── model_comparison.csv
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Excludes raw Datasets/, caches & checkpoints
├── LICENSE                                     # MIT License
└── README.md
```

### Evaluation Plots

![ROC, PR Curve, and Similarity Distribution](Results/roc_pr_distribution.png)

![Confusion Matrix — AdaptiveECOS (Monday p3.0)](Results/confusion_matrix.png)

---

## Quickstart

1. **Clone & install dependencies**
   ```bash
   git clone https://github.com/harshitttiwari/Adaptive-Anomaly-Detector.git
   cd Adaptive-Anomaly-Detector
   pip install -r requirements.txt
   ```

2. **Prepare the dataset** *(not included in repo)*  
   Download the CIC-IDS2017 daily CSV files and place them in:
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
   Set `MAX_ROWS_PER_DAY = None` in Cell 1 to run on the full dataset instead of the default `40,000` rows/day uniform sample.

---

## Loading the Saved Artifact

```python
import numpy as np

art = np.load("Models/adaptive_ecos_cicids2017_artifacts.npz", allow_pickle=True)
weights = art["normal_weights"]     # shape (148, 77), float32
keep_mask = art["keep_mask"]        # shape (80,), bool
inf_lo, inf_hi = art["inf_lo"], art["inf_hi"]
center, scale = art["center"], art["scale"]
clip_val = float(art["clip_val"][0])
top_k = int(art["top_k"][0])
threshold = float(art["threshold"][0])
```

To score a raw 80-feature matrix `X_raw`: cap `+/-Inf` with `(inf_lo, inf_hi)`, apply `np.sign(X) * np.log1p(np.abs(X))`, slice `[:, keep_mask]`, compute `(X - center) / scale`, clip to `[-clip_val, clip_val]`, cast to `float32`, compute the max `Top-K` similarity against `weights`, and flag rows where `similarity < threshold`.

---

## Reference

Liao, Y., Vemuri, V. R., & Pasos, A. *A General Framework for Adaptive Anomaly Detection with Evolving Connectionist Systems.* University of California, Davis.
