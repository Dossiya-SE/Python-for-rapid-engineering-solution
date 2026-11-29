# Python for Rapid Engineering Solutions

**Scientific Computing · Statistical Analysis · Engineering Applications**

EEE 591 | Arizona State University

## Overview

Application of Python to multivariate data exploration, statistical computation and scientific visualization. The case study investigates associations among recorded variables in a heart dataset.

## Mathematical Methods

**270 observations · 13 predictors · 1 target (`a1p2`)**

| Method | Computational output |
|---|---|
| Descriptive statistics | Distributions and summary statistics |
| Sample covariance | Absolute covariance matrix and ranked pairs |
| Pearson correlation | Absolute correlation matrix and target associations |
| Multivariate exploration | Scatter matrix and class-wise visualization |

```math
S=\frac{1}{n-1}\sum_{k=1}^{n}(x_k-\bar{x})(x_k-\bar{x})^\top,
\qquad r_{ij}=\frac{S_{ij}}{\sqrt{S_{ii}S_{jj}}}.
```

Covariance is scale-dependent. Correlation is used here as an **association diagnostic**, not evidence of causation. Absolute values retain magnitude, not direction.

## Computational Evidence

<p align="center"><img src="../../assets/eda-mathematical-map.svg" width="100%" alt="Mathematical framework for exploratory data analysis" /></p>

<p align="center">
  <img src="../../assets/correlation_heatmap.png" width="32%" alt="Correlation heatmap" />
  <img src="../../assets/covariance_heatmap.png" width="32%" alt="Covariance heatmap" />
  <img src="../../assets/pairplot.png" width="32%" alt="Pairwise scatter matrix" />
</p>

## Reproducibility

Run the following commands from the repository root.

The original Python implementation was recovered from [repository history](https://github.com/Dossiya-SE/Python-for-rapid-engineering-solution/blob/a4b85a94d0ffa67e5802429f5ecb5b6f9e9f2be6/Problem1_of_Project1.py), replacing placeholder code.

```bash
python -m pip install -r requirements.txt
MPLBACKEND=Agg python Problem1_of_Project1.py
```

Outputs are written to `problem1_outputs/`. The archived figures remain artifact-verifiable but not yet source-reproducible until their equivalence to regenerated outputs is verified. Dataset provenance and clinical validity remain unverified.

## Resources

[Technical report](../../Project1_Dossiya.pdf) · [Dataset](../../heart1.csv) · [Python source](../../Problem1_of_Project1.py) · [Dependencies](../../requirements.txt) · [MIT License](../../LICENSE)
