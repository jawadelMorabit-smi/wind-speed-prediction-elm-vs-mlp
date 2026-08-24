# Wind Speed Prediction — ELM vs MLP

**Comparing an Extreme Learning Machine and a Multi-Layer Perceptron on hourly wind-speed forecasting**
*Mini-project · Artificial Neural Networks · Master BIAM 2025–2026*

> 🇫🇷 [Readme en français](README.fr.md)

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.3-orange)

---

Forecast hourly wind speed at time **t+11** from the 10 previous observations (sliding window), comparing two neural approaches with opposite training philosophies:

- **ELM** (Extreme Learning Machine) — random input weights, closed-form output weights via Moore–Penrose pseudo-inverse. Trains in milliseconds.
- **MLP** (Multi-Layer Perceptron, 10→50→25→1, ReLU + Adam) — iterative backpropagation with early stopping.

## Results

![ELM vs MLP predictions comparison](figures/predictions_comparison.png)

**Test set (198 samples):**

| Metric | ELM | MLP |
|---|---|---|
| RMSE | 4.812 | **4.062** |
| MAE | 1.960 | **1.134** |
| R² | 0.288 | **0.493** |
| MAPE | 35.17% | **14.08%** |
| Training time | **0.042 s** | 0.231 s |

## Key findings

- **MLP wins on every quality metric**: RMSE 15.6% lower, R² 70.7% higher, residuals near-Gaussian vs. ELM's skewed tail.
- **ELM is 5.5× faster** (0.04 s!) but predicts physically impossible *negative wind speeds* (down to −2.3 m/s) and generalizes poorly (test/train RMSE ratio 1.75).
- The MLP's only weakness is **underestimating extreme gusts** — the safer failure mode for operational use.
- Verdict: for this task, the MLP's extra 0.19 s of training buys reliability the ELM can't match.

## Repository layout

```
├── mini_projet.ipynb      # Full executed study: data → both models → evaluation
├── ELM_Regressor.py       # Standalone ELM implementation (NumPy, pseudo-inverse)
├── MLP_Regressor.py       # Standalone MLP (scikit-learn MLPRegressor)
├── data/windSpeedData.txt # Hourly wind speed series (1000 points)
└── figures/               # Result figure
```

## Run

```bash
pip install -r requirements.txt
jupyter notebook mini_projet.ipynb     # or: python MLP_Regressor.py / python ELM_Regressor.py
```

## Author

**Jaouad El Morabit** — Master BIAM 2025–2026
More: [video-object-tracking-portfolio](https://github.com/jawadelMorabit-smi/video-object-tracking-portfolio) · [eye-cataract-detection](https://github.com/jawadelMorabit-smi/eye-cataract-detection) · [radiogenomics-analytics-framework](https://github.com/jawadelMorabit-smi/radiogenomics-analytics-framework)
