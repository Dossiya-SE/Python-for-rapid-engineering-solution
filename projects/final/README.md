# Final Project — Adaptive Controlled Chunked Gaussian Classifier

**Missing-data classification with controlled feature chunking | July 2026**

## Problem and scale

| Design parameter | Value |
|---|---:|
| Training samples | 70,000 |
| Test samples | 30,000 |
| Features | 10,000 |
| Classes | 100 |
| Vertical chunks | 10 × 1,000 features |
| Maximum active-feature fraction | 25% |

The assignment assumes missing completely at random (MCAR). Two classifiers compare training-mean imputation against observed-only parameter estimation and scoring.

## Mathematical method

```math
\hat c(x)=\arg\min_c\sum_{j\in O(x)}\frac{(x_j-\mu_{cj})^2}{\max(\sigma_j^2,\epsilon)},\qquad \epsilon=10^{-6}.
```

Here O(x) is the observed feature set for the imputation-free method; the imputation-based method uses all coordinates after filling missing entries with training means. Shared pooled within-class variances define diagonal feature weights. Class-independent terms are omitted in the implementation without changing the minimum-distance decision.

## Computational architecture

- Additive chunkwise scores and vectorized matrix products.
- Float32 features and parameters; float64 accumulated scores.
- Test-row batches of 2,048; controlled Dask execution with two chunks, or sequential fallback.
- At most 2,000 distinct active features (20%) under the configured parallel path. This is a feature-count bound, not a measured peak RAM bound.

## Resources and execution

[Python source](gaussian_classifier.py) · [Dependencies](requirements.txt)

From this directory, install dependencies using `python -m pip install -r requirements.txt` and run `python gaussian_classifier.py`.

The script expects `final_dataset/train/` and `final_dataset/test/`, each containing ten feature Parquet files and `labels_param.parquet` with the assignment metadata. The dataset and full-scale accuracy/runtime logs were not supplied. Syntax was checked; full-scale execution is unverified. Original AI-use disclosure is preserved; student ID and shared-conversation URL were removed for public release.
