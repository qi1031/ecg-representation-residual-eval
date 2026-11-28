# Handcrafted, Spectral, and Deep Representations for 12-Lead Electrocardiogram Classification

Reproducibility package accompanying the manuscript:

> **Handcrafted, Spectral, and Deep Representations for 12-Lead Electrocardiogram Classification: Residual Value and External Validation**

This package contains the complete analysis code, fixed patient-level fold manifests, hyperparameter configurations, and derived metric/prediction tables. **No raw patient ECG waveforms are redistributed.**

---

## 1. Repository Structure

```text
.
├── configs/
│   ├── project.yaml          # Central portable path & seed configuration
│   ├── phase1_mve.yaml       # Frozen Phase 1 handcrafted/spectral protocol
│   └── phase2.yaml           # Frozen Phase 2 deep & residual-fusion protocol
├── data/
│   ├── phase0/               # PhysioNet SNOMED-CT mapping tables
│   └── phase1/               # Fixed 5-fold patient-level manifests (3 seeds) & feature dictionary
├── outputs/
│   ├── phase1_mve/           # Handcrafted (A), spectral (B), A+B, and age+sex CV metrics & predictions
│   ├── phase2_c/             # End-to-end ResNet1D and TCN CV metrics & predictions
│   ├── phase2_dprime/        # Frozen-backbone matched residual test (C-only, C+A, C+B, C+A+B)
│   ├── phase3_final_test/    # Held-out fold-10 final test metrics, deltas & predictions
│   ├── phase4_5_georgia_cd/  # Zero-shot Georgia CD external validation metrics, manifests & predictions
│   └── phase5_supplementary/ # Post hoc linear representation probing & end-to-end joint ResNet1D control
├── scripts/                  # End-to-end training, evaluation, probing, and analysis scripts
├── src/                      # Core modules (preprocessing, feature extraction, ResNet1D/TCN, metrics)
├── tests/                    # Unit and data-leakage integrity tests
└── requirements.txt          # Python dependencies
```

> Note: Large derived prediction CSV tables are stored in gzip-compressed format (`*.csv.gz`) to keep the repository lightweight.

---

## 2. Environment Setup

Tested on Python 3.12 with PyTorch 2.6 (CUDA 12.4) on an NVIDIA RTX 4060 GPU.

```bash
pip install -r requirements.txt
pytest tests/ -v
```

---

## 3. Data Preparation (No Raw Data Included)

Download the two publicly available de-identified datasets from PhysioNet and place them under `data/raw/` (or update `ptbxl_root` and `georgia_root` in `configs/project.yaml`):

1. **PTB-XL (v1.0.3)**: [https://physionet.org/content/ptb-xl/](https://physionet.org/content/ptb-xl/)  
   Place at `data/raw/ptb-xl/`.
2. **Georgia 12-Lead ECG Challenge Database** (PhysioNet/Computing in Cardiology Challenge 2021, v1.0.3 headers, DOI `10.13026/34va-7q14`): [https://physionet.org/content/challenge-2021/1.0.3/](https://physionet.org/content/challenge-2021/1.0.3/)  
   Place at `data/raw/georgia/`.

---

## 4. Reproduction Pipeline

All commands are executed from the repository root.

### Phase 1 — Labels, Handcrafted (A) & Spectral (B) Features, and Classical Baselines
```bash
python scripts/build_labels.py
python scripts/build_features.py
python scripts/run_mve.py
python scripts/analyze_mve.py
```

### Phase 2 — Deep Waveform Models (C) and Frozen-Backbone Residual Control
```bash
python scripts/build_dl_cache.py
python scripts/run_c.py
python scripts/analyze_c.py

# Frozen-backbone embeddings and matched residual heads (C-only, C+A, C+B, C+A+B)
python scripts/build_dprime_embeddings.py
python scripts/train_dprime_heads.py
python scripts/analyze_dprime.py
```

### Phase 3 — Held-Out Fold-10 Final Evaluation (Folds 1–9 → Fold 10)
```bash
python scripts/phase3_train_final.py
python scripts/phase3_test_fold10.py
python scripts/analyze_phase3.py
```

### Phase 4 — Zero-Shot Georgia CD External Validation
```bash
python scripts/phase4_5b_preprocess.py
python scripts/phase4_5b_infer.py
python scripts/phase4_5b_metrics.py
python scripts/phase4_5b_pairwise.py
```

### Phase 5 — Post Hoc Mechanistic Probing and End-to-End Joint Fusion Control
```bash
# Linear representation probing (RidgeCV across all 60 outer CV folds x 58 features)
python scripts/phase5_probing.py

# End-to-end joint ResNet1D fusion control (E2E-C+A+B vs. matched E2E-C-only)
python scripts/phase5_e2e_fusion.py --mode cv --tasks MI CD --seeds 20251019
python scripts/phase5_e2e_fusion.py --mode fold10 --tasks MI CD --seeds 20251019 20251020 20251021
```

---

## 5. Reproducibility Notes

- **Fixed seeds**: `20251019`, `20251020`, `20251021`.
- **Patient-level isolation**: All PTB-XL splits strictly respect the official patient-level `strat_fold` partitions; exact fold assignments are preserved in `data/phase1/folds_*.csv`.
- **Determinism**: ResNet1D runs used deterministic cuDNN settings in the frozen residual and final-test phases; TCN runs used `cudnn.benchmark = True` due to ~36x slowdown under deterministic dilated convolutions (as reported in the manuscript).
- **Licensing & Archival**: Upon acceptance, this reproducibility package will be archived in a permanent DOI-bearing public repository.
