# PAPF Reproduction: Physics-Constrained Sequence Learning for Production Forecasting

Reproduction and extension of a published physics-constrained GRU-attention model on the Volve field.

Part of my M.Sc. thesis *Predicting Oil Production Using Hybrid Machine Learning Methods* (Petroleum Reservoir Engineering, Iran University of Science and Technology, 2026). The thesis document itself is not published here; this repository contains the code only.

## Overview
This repository reproduces **PAPF**, the physics-constrained sequence-to-sequence GRU model with attention by Chang et al., *Geoenergy Science and Engineering* (2023), from the authors' released code (https://github.com/changji95/PAPF, MIT licence). The original model and code belong to the original authors; their README is kept in `UPSTREAM_README.md` and their licence in `LICENSE`.

My additions are a fair evaluation on well F-12 with a locked test, a version that uses past inputs only (no future operating parameters), PSO hyperparameter search with inner cross-validation, extra metrics and forecast plots.

## Data
Daily production data from the **Equinor Volve open dataset** (2018 release, `Volve production data.xlsx`, sheet *Daily Production Data*). Download it from Equinor's data-sharing page (https://www.equinor.com/energy/volve-data-sharing) and use it under Equinor's licence terms. The raw data, trained models and outputs are not included in this repository.

## Project structure
| File | Purpose |
|---|---|
| `preprocess.py`, `main.py`, `model.py`, `utils.py` | Original PAPF pipeline (upstream) |
| `prepare_f12_fair.py`, `train_f12_fair.py` | Fair F-12 setup and training |
| `pso_papf_inner_cv.py`, `pso_round2_resume.py`, `train_papf_pso_final.py` | PSO hyperparameter search and final training |
| `evaluate_f12_locked_test.py`, `evaluate_pso_f12_once.py`, `evaluate_extra_metrics.py` | Locked-test evaluation and extra metrics |
| `generate_hybrid3_final_results.py`, `plot_hybrid3_forecast.py` | Results tables and plots |

## Results
A key finding of the reproduction: the model's accuracy depends strongly on operating parameters known over the forecast horizon; with past inputs only, accuracy drops sharply. This matters when judging which inputs are truly available at forecast time.

## How to run
See `UPSTREAM_README.md` for the original commands; run the F-12 scripts afterwards in the order listed above.

## Tech stack
Python, PyTorch (GRU, attention), PSO, scikit-learn, pandas

## About
This repository is one of a series of seven forecasting projects on the Volve field: five hybrid models I developed and two published models I reproduced.

Author: **Yaseen Nashwan Al-Yozbakee**, Petroleum Engineer (M.Sc. Reservoir Engineering, IUST).
