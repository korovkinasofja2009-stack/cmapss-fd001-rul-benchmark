# Can Engine Sensors Predict Turbofan Degradation?
**A Reproducible Machine-Learning Study of Remaining Useful Life Using NASA’s C-MAPSS FD001 Dataset**

* **Author:** Sofia Korovkina
* **Submission:** International STEM Research Challenge (ISRC) Journal, 2026
* **Full Paper (PDF):** [Korovkina_ISRC_2026_Turbofan_RUL_Final.pdf](./Korovkina_ISRC_2026_Turbofan_RUL_Final.pdf)

## Overview
This repository contains the complete, leakage-free Python pipeline used to evaluate multivariate gas-path sensor models against a cycle-only linear baseline on the NASA C-MAPSS FD001 turbofan simulation dataset.

## Key Results (100-Engine Test Set)

| Model | Features | Test MAE (cycles) | Test RMSE (cycles) | Test R² |
| :--- | :--- | :---: | :---: | :---: |
| **Model A (Baseline)** | Cycle count only | 33.81 | 39.65 | 0.089 |
| **Model C (Top-3 Ridge)** | `s11`, `s4`, `s12` | 28.45 | 35.08 | 0.288 |
| **Model B (14-Sensor Ridge)** | 14 active sensors | **25.52** | **31.91** | **0.410** |

## How to Run
1. Download the NASA C-MAPSS FD001 dataset (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`) into the root directory.
2. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```
3. Run the benchmark script:
   ```bash
   python run_experiment.py
   ```
