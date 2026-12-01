# Python for Rapid Engineering Solutions

## Scientific abstract

**Scope and maturity:** Scientific computing · academic coursework.

Implements numerical linear algebra, quadrature, ODE solvers, nonlinear estimation, statistical learning, and discrete engineering optimization in Python. Archived coursework includes classification accuracy of 86.42%, PCA/MLP accuracy of 85.71% at 11 components, and diode ideality factor 1.07. Some inputs and licensed tools are unavailable; archived results are not uniformly independently reproducible.

**Scientific Computing · Statistical Learning · Engineering Optimization**

EEE 591 | Arizona State University

Applied mathematics and Python implementations for numerical computation, engineering simulation and data-driven modeling.

## Projects

| Investigation | Mathematical and computational methods | Coursework evidence |
|---|---|---|
| [Project 1 — Statistical Learning](projects/project1-statistical-learning/README.md) | Covariance, correlation, classification, majority voting | 86.42% archived accuracy |
| [Project 2 — PCA and Neural Networks](projects/project2-dimensionality-reduction/README.md) | Dimensionality reduction, MLP, parameter sweep | 85.71% at 11 components |
| [Project 3 — Nonlinear Diode Modeling](projects/project3-nonlinear-modeling/README.md) | Nonlinear root finding, least squares | Ideality factor 1.07 |
| [Project 4 — CMOS Inverter Optimization](projects/project4/README.md) | HSPICE automation, discrete optimization | 36 simulations; 0.7174 ns minimum delay |
| [Final — Chunked Gaussian Classifier](projects/final/README.md) | Missing-data estimation, Gaussian discrimination, parallel computation | Designed for 100,000 samples and 10,000 features |
| [Extra Credit — Bit Demodulation](projects/extra-credit/README.md) | Classical phase estimation, MLP classification | Archived BER: 4.35% classical; 4.80% ML |

## [Homework and Additional Assignment](homework/README.md)

Number theory, numerical quadrature, modified nodal analysis, Monte Carlo simulation, differential equations, Fourier filtering, object-oriented computation and ensemble learning.

## Computational evidence

<p align="center">
  <img src="assets/correlation_heatmap.png" width="31%" alt="Absolute correlation heatmap" />
  <img src="assets/covariance_heatmap.png" width="31%" alt="Absolute covariance heatmap" />
  <img src="assets/pairplot.png" width="31%" alt="Pairwise scatter matrix" />
</p>

[Exploratory data analysis](projects/eda/README.md) · [Inverter-chain numerical sweep](projects/project4/results_sweep.csv)

## Reproducibility

EDA, HSPICE and final classifier source are available. Additional coursework scripts, notebooks and selected results are available in the linked project and homework directories. Some inputs and licensed software are not distributed. Original EDA source replaced placeholder code; archived figures remain artifact-verifiable but not yet source-reproducible until equivalence is checked. Correlation is used here as an **association diagnostic**, not evidence of causation.

[Dependencies](requirements.txt) · [MIT License](LICENSE)
