# Python for Rapid Engineering Solutions

**Scientific Computing · Statistical Learning · Engineering Optimization**

EEE 591 | Arizona State University

Python-based mathematical modeling, scientific visualization, simulation automation and memory-constrained classification.

## Projects

| Project | Mathematical and computational methods | Evidence |
|---|---|---|
| [1 · Exploratory Data Analysis](projects/eda/README.md) | Descriptive statistics, covariance, Pearson correlation, scatter matrices | 270 observations; 13 predictors; 1 target |
| [4 · CMOS Inverter-Chain Optimization](projects/project4/README.md) | HSPICE automation, discrete parameter sweep, geometric sizing | 36 successful simulations; minimum delay 0.7174 ns |
| [Final · Adaptive Controlled Chunked Gaussian Classifier](projects/final/README.md) | Diagonal Gaussian discrimination, missing-data estimation, vectorized scoring, controlled Dask parallelism | Designed for 100,000 samples, 10,000 features and 100 classes |

## Computational Evidence

<p align="center">
  <img src="assets/correlation_heatmap.png" width="31%" alt="Absolute correlation heatmap" />
  <img src="assets/covariance_heatmap.png" width="31%" alt="Absolute covariance heatmap" />
  <img src="assets/pairplot.png" width="31%" alt="Pairwise scatter matrix" />
</p>

**Inverter-chain sweep:** 30 pF load; best tested design: fan = 3, seven stages. [Numerical results](projects/project4/results_sweep.csv).

**Gaussian classifier:** ten 1,000-feature chunks; two concurrent chunks activate 20% of features against a 25% limit. Full-scale accuracy and runtime are not documented in the supplied files.

## Reproducibility

- EDA: original implementation restored from repository history, replacing placeholder code. Archived figures are artifact-verifiable but not yet source-reproducible until equivalence is checked.
- HSPICE: archived sweep results are internally consistent; rerunning requires licensed HSPICE and the CMOS model library.
- Classifier: source available; rerunning requires the original Parquet dataset.

Correlation is used here as an **association diagnostic**, not evidence of causation.

[Dependencies](requirements.txt) · [MIT License](LICENSE)
