# ML-Based Continuous Authentication

User authentication from accelerometer (movement) data using a feed-forward neural network (`patternnet`) in MATLAB. Built for the PUSL3123 *AI and Machine Learning* coursework.

The system learns to identify **10 users** from their acceleration patterns and is evaluated both as an identifier (accuracy) and as a biometric verifier (FAR / FRR / EER), including how well it holds up when tested on a *different day* than it was trained on.

## What it does

| Task | Description |
|------|-------------|
| **Task 1** | Descriptive statistics: inter-user vs intra-user variance and per-feature Fisher ratio |
| **Task 2** | Baseline `patternnet(10)` across 3 feature sets, same-day vs cross-day |
| **Task 3** | Optimisation: hidden layer size, training function, Fisher feature selection, PCA, score-level fusion, final held-out test |

Feature sets: `FreqD` (43 features), `TimeD` (88 features), `TimeD_FreqD` (131 features).

## Project structure

```
cw_main.m      Main pipeline (runs Tasks 1-3, writes everything to results/)
cw_run.m       Trains and evaluates one patternnet configuration
cw_load.m      Loads the dataset for a feature set and day condition
cw_split.m     Stratified train/validation split
cw_fisher.m    Fisher ratio (inter/intra-user variance) per feature
cw_fusion.m    Score-level fusion of per-domain networks
cw_verify.m    FAR, FRR and EER from network scores
CW_Data/       Accelerometer dataset (10 users, .mat files)
results/       Output figures, CSV tables and the run log
```

## Requirements

- MATLAB
- Deep Learning Toolbox
- Statistics and Machine Learning Toolbox

## How to run

1. Clone the repo and open the folder in MATLAB.
2. Run:
   ```matlab
   >> cw_main
   ```
3. Figures, CSV tables, `cw_results.mat` and `cw_log.txt` are written to `results/`.

## Key results

Baseline (`patternnet(10)`, `trainscg`), averaged over 10 repeats:

| Feature set | Same-day acc. | Cross-day acc. | Cross-day EER |
|-------------|--------------|----------------|---------------|
| FreqD       | 87.73%       | 74.50%         | 9.43%         |
| TimeD       | 96.82%       | 88.22%         | 4.50%         |
| TimeD_FreqD | 97.45%       | 86.58%         | 7.48%         |

Time-domain features generalise best across days. In Task 3 the optimised model (`trainbr`, 20 hidden neurons, all 88 TimeD features) was compared with the baseline on a held-out test half that was never used for model selection:

| Model | Accuracy | EER |
|-------|----------|-----|
| Baseline | 90.11% | 3.89% |
| Optimised | 91.39% | 2.06% |

The EER improvement is statistically significant (paired t-test, p = 0.026); the accuracy improvement is not (p = 0.33).

## Notes

- Configurations are selected by **EER**, since it is the relevant metric for authentication. Selecting by accuracy would have picked a different model; this is discussed in the coursework report.
- Figures (ROC curves, confusion matrices, Fisher profiles, optimisation plots) are in `results/`.

## Disclaimer

- This repository is created for AI/ML coursework and is not intended for commercial use.
