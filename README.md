# Can Engine Sensors Predict Turbofan Degradation?

**A Reproducible Machine-Learning Study of Remaining Useful Life Using NASA's C-MAPSS FD001 Dataset**

* **Author:** Sofia Korovkina
* **Submission:** International STEM Research Challenge (ISRC) Journal, 2026 (`ISRCJ-2026-0012`, Revised Manuscript)
* **Full Revised Paper (PDF):** [Korovkina_ISRCJ_2026_0012_Revised.pdf](Korovkina_ISRCJ_2026_0012_Revised.pdf)

## Overview

This repository contains the complete, leakage-free Python pipeline (`run_experiment.py`) used to evaluate multivariate gas-path sensor models against cycle-only and constant baselines on the NASA C-MAPSS FD001 turbofan simulation dataset. All preprocessing, fold-internal top-3 feature selection, logarithmic hyperparameter tuning, bootstrap confidence intervals, and diagnostic figures are reproducible from a single script.

## Key Results (100-Engine Test Set)

| Model Configuration | Input Features | Test MAE (cycles) | Test RMSE (cycles) | Test R² | Mean Signed Bias |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mean Baseline** | Constant (training mean) | 40.88 | 52.62 | −0.604 | +32.29 |
| **Cycle-Only OLS** | 1 (`cycle`) | 33.81 | 39.65 | 0.089 | +15.98 |
| **Cycle-Only Ridge ($\alpha=10$)** | 1 (`cycle`) | 33.81 | 39.65 | 0.090 | +15.99 |
| **14-Sensor OLS** | 14 active sensors | 25.54 | 31.95 | 0.409 | +21.17 |
| **Top-3 Sensor Ridge ($\alpha=250$)** | 3 (`s11`, `s4`, `s12`) | 28.45 | 35.05 | 0.288 | +22.26 |
| **14-Sensor Ridge ($\alpha=500$)** | **14 active sensors** | **25.46** | **31.79** | **0.415** | **+21.08** |

* **RMSE Reduction (14-Sensor Ridge vs. Cycle-Only OLS):** −7.87 cycles (−19.8%), 95% paired bootstrap CI: **[2.28, 13.72] cycles** (10,000 resamples, seed 42).
* **Retained Improvement (Top-3 Sensors):** 58.4% of the full 14-sensor RMSE reduction.

## How to Run

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` from the NASA C-MAPSS archive in the repository root and run:

```bash
python run_experiment.py
```
