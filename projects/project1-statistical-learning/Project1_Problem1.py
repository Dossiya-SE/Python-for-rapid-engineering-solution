# %%
###############################################################################
# Project 1 - Problem 1                                                       #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 591: Python for Rapid Engineering Solutions                     #
# Assignment: Project 1 - Problem 1 (Statistical Analysis of Heart DB)        #
# Topic: Correlation / Covariance Study for Heart Disease                     #
# Date: June 1, 2026 (Africa/Kigali)                                          #
#                                                                             #
# Note: I did not use AI. I used my own previous code from Spring 2026.       #
#                                                                             #
# Documentation Consulted:                                                    #
#   - pandas DataFrame.corr / .cov / .unstack                                 #
#   - seaborn heatmap / pairplot                                              #
###############################################################################

# %%
###############################################################################
# Imports                                                                     #
###############################################################################
import os                          # interacting with the operating system: file handling and directory management
import textwrap                    # wrapping long printed text so it displays cleanly in the notebook output
import numpy as np                 # numerical operations and array manipulation
import pandas as pd                # data manipulation and analysis with DataFrames
import matplotlib.pyplot as plt    # creating and saving the figures
import seaborn as sns              # higher-level statistical visualizations (heatmap, pairplot)

# %%
###############################################################################
# Configuration and Plot Style                                                #
###############################################################################
# All tunable settings are kept here in one place so that nothing is hard-coded deeper in the code.
DATA_PATH  = "heart1.csv"        # path to the dataset, expected in the same folder as this notebook
TARGET     = "a1p2"              # outcome column to analyze (1 = absence, 2 = presence)
OUTPUT_DIR = "problem1_outputs"  # directory where the generated figures and tables will be saved

# Use one consistent professional visual style across all figures in the notebook.
sns.set_theme(style="whitegrid", context="notebook")

# Class colors are used in plots where observations are separated by the heart-disease outcome.
CLASS_PALETTE = {
    1: "#1f77b4",   # absence of heart disease
    2: "#d62728"    # presence of heart disease
}

# A diverging palette is used for signed matrix heatmaps because both positive and negative values matter.
HEATMAP_CMAP = "vlag"

# %%
###############################################################################
# Output Folder                                                               #
###############################################################################
# Create the output directory if it does not already exist. exist_ok=True ignores the error that
# would occur if the folder is already present, so the code runs without interruption.
os.makedirs(OUTPUT_DIR, exist_ok=True)

def outpath(name):
    # Return the full path of a file inside OUTPUT_DIR by joining the folder with the given filename,
    # so that every saved file is written to the correct, OS-independent location.
    return os.path.join(OUTPUT_DIR, name)

# %%
###############################################################################
# Load Data                                                                   #
###############################################################################
# Read the heart database CSV into a pandas DataFrame: a 2-D table where each row is one patient
# and each column is one medical measurement or personal-information feature plus the outcome column.
df = pd.read_csv(DATA_PATH)

# %%
###############################################################################
# Check: Shape and Columns                                                    #
###############################################################################
# Print the shape and the column names to confirm that the dataset loaded correctly and matches
# the expected structure before performing any analysis.
print("Shape (rows, cols):", df.shape)
print("Columns:", list(df.columns))

# %%
###############################################################################
# Check: Preview Rows                                                         #
###############################################################################
# Display the first few rows to catch obvious parsing problems such as shifted columns,
# a wrong delimiter, or text appearing where numbers are expected.
df.head()

# %%
###############################################################################
# Check: Data Types                                                           #
###############################################################################
# Print the data type and non-null count of every column. Confirming that all features are numeric
# matters because correlation, covariance, and later classification models require numerical inputs.
df.info()

# %%
###############################################################################
# Check: Missing Values                                                       #
###############################################################################
# isna() marks each empty/NaN cell as True and .sum() counts them per column.
# A result of all zeros confirms the dataset is complete, so no imputation is needed.
print(df.isna().sum())

# %%
###############################################################################
# Check: Class Balance                                                        #
###############################################################################
# Count how many patients fall in each class of the target.
# The target code is 1 = absence of heart disease and 2 = presence of heart disease.
print(df[TARGET].value_counts().sort_index())

# %%
###############################################################################
# Check: Summary Statistics                                                   #
###############################################################################
# describe() reports count, mean, standard deviation, min, quartiles, and max for each feature.
# The ranges show which variables are on very different scales.
df.describe()

# %%
###############################################################################
# Correlation Matrix                                                          #
###############################################################################
# Compute the signed Pearson correlation matrix first. This keeps the direction of each relationship:
# positive values mean the variables tend to increase together, while negative values mean one tends
# to increase as the other decreases. Then create an absolute-value version only for ranking strength.
corr_signed = df.corr(numeric_only=True)
corr_abs = corr_signed.abs()

# Save both matrices so the report can show either direction or strength as needed.
corr_signed.to_csv(outpath("correlation_matrix_signed.csv"))
corr_abs.to_csv(outpath("correlation_matrix_abs.csv"))

corr_signed

# %%
###############################################################################
# Correlation Heatmap                                                         #
###############################################################################
# Draw a heatmap of the signed correlation matrix. This is the best general-purpose correlation
# heatmap for the project because it preserves both strength and direction. The diverging palette
# is centered at zero so positive and negative relationships are visually balanced.
plt.figure(figsize=(11, 9))
sns.heatmap(
    corr_signed,
    annot=True,
    fmt=".2f",
    cmap=HEATMAP_CMAP,
    center=0,
    square=True,
    linewidths=0.4,
    linecolor="white",
    annot_kws={"size": 7}
)
plt.title("Correlation Matrix (signed)")
plt.tight_layout()
plt.savefig(outpath("corr_heatmap_signed.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
###############################################################################
# Top Feature-Feature Correlations                                            #
###############################################################################
# The correlation matrix is symmetric with 1s on the diagonal, so each pair appears twice.
# np.tri(rows, cols, k=-1) builds a strict lower-triangle of ones and .T flips it to the strict
# upper triangle; multiplying element-wise keeps one copy of each pair and zeroes the diagonal.
# corr_abs is used here because both strong positive and strong negative relationships matter.
corr_nodup = corr_abs * np.tri(*corr_abs.values.shape, k=-1).T

# unstack() flattens the 2-D matrix into a 1-D Series of (feature, feature) -> value. We drop
# the zeros, remove pairs that include the target, and sort strongest first.
pairs = corr_nodup.unstack()
pairs = pairs[(pairs > 0) &
              (pairs.index.get_level_values(0) != TARGET) &
              (pairs.index.get_level_values(1) != TARGET)].sort_values(ascending=False)

print("Top 10 predictor-to-predictor correlations by absolute value:")
print(pairs.head(10).round(3).to_string())

# %%
###############################################################################
# Correlation With Target (Signed)                                            #
###############################################################################
# Use the signed correlation matrix for the target so the direction is not lost. Sort by absolute
# strength so the strongest predictors appear first, while still reporting the signed value.
signed = corr_signed[TARGET].drop(TARGET)
signed = signed.reindex(signed.abs().sort_values(ascending=False).index)

target_corr = pd.DataFrame({
    "abs_r": signed.abs().round(3),
    "signed_r": signed.round(3),
    "direction": np.where(signed >= 0, "risk (+)", "protective (-)"),
})

print("Correlation with target variable:")
print(target_corr.to_string())
target_corr.to_csv(outpath("correlation_with_target.csv"))

# %%
###############################################################################
# Covariance Matrix                                                           #
###############################################################################
# The instructor allows the correlation coefficient matrix instead of covariance for Problem 1, but
# keeping covariance is useful as supporting analysis. Compute signed covariance first to preserve
# direction, then create an absolute-value version only for ranking strength.
cov_signed = df.cov(numeric_only=True)
cov_abs = cov_signed.abs()

# Save both covariance versions for completeness and for possible use in the written report.
cov_signed.to_csv(outpath("covariance_matrix_signed.csv"))
cov_abs.to_csv(outpath("covariance_matrix_abs.csv"))

cov_signed

# %%
###############################################################################
# Covariance Heatmap                                                          #
###############################################################################
# Draw a heatmap of the signed covariance matrix. Covariance is scale-dependent, so large-scale
# features can dominate the figure; this is why correlation is usually easier to interpret here.
# The same diverging heatmap palette is used to keep all matrix plots visually consistent.
plt.figure(figsize=(11, 9))
sns.heatmap(
    cov_signed,
    annot=False,
    cmap=HEATMAP_CMAP,
    center=0,
    square=True,
    linewidths=0.4,
    linecolor="white"
)
plt.title("Covariance Matrix (signed) - scale-dependent")
plt.tight_layout()
plt.savefig(outpath("cov_heatmap_signed.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
###############################################################################
# Top Feature-Feature Covariances                                             #
###############################################################################
# Apply the same de-duplication trick used for correlation, this time to absolute covariance.
# The signed covariance is also reported so the direction of each relationship is visible.
cov_nodup = cov_abs * np.tri(*cov_abs.values.shape, k=-1).T
cov_pairs_abs = cov_nodup.unstack()
cov_pairs_abs = cov_pairs_abs[(cov_pairs_abs > 0) &
                              (cov_pairs_abs.index.get_level_values(0) != TARGET) &
                              (cov_pairs_abs.index.get_level_values(1) != TARGET)].sort_values(ascending=False)

# Build a small table that keeps the absolute covariance for ranking and the signed covariance for direction.
top_cov = pd.DataFrame({
    "abs_cov": cov_pairs_abs.head(10).round(3),
    "signed_cov": [round(cov_signed.loc[row, col], 3) for row, col in cov_pairs_abs.head(10).index]
})

print("Top 10 predictor-to-predictor covariances by absolute value:")
print(top_cov.to_string())

# %%
###############################################################################
# Covariance With Target                                                      #
###############################################################################
# Covariance of each predictor with the outcome, sorted by absolute strength. This is scale-dependent,
# so interpretation should rely mainly on the correlation ranking above.
cov_target_signed = cov_signed[TARGET].drop(TARGET)
cov_target_signed = cov_target_signed.reindex(cov_target_signed.abs().sort_values(ascending=False).index)

cov_with_target = pd.DataFrame({
    "abs_cov": cov_target_signed.abs().round(3),
    "signed_cov": cov_target_signed.round(3),
    "direction": np.where(cov_target_signed >= 0, "risk (+)", "protective (-)"),
})

print("Covariance with target variable:")
print(cov_with_target.to_string())
cov_with_target.to_csv(outpath("covariance_with_target.csv"))

# %%
###############################################################################
# Pair Plot                                                                   #
###############################################################################
# Create a pair plot: a grid of scatter plots for every pair of predictor variables.
# hue=TARGET colors the points by class, so we can visually inspect whether the heart-disease
# classes separate. The target column is used only for color, not as an axis, because it is the
# outcome we are trying to predict. corner=True draws only the lower triangle because the upper
# half is its mirror image. The same class palette is used here so class colors stay consistent.
feature_cols = [col for col in df.columns if col != TARGET]

pp = sns.pairplot(
    df,
    vars=feature_cols,
    hue=TARGET,
    palette=CLASS_PALETTE,
    corner=True,
    height=1.2,
    diag_kind="hist",
    plot_kws={
        "alpha": 0.65,
        "s": 14,
        "edgecolor": "white",
        "linewidth": 0.25
    },
    diag_kws={
        "alpha": 0.75,
        "edgecolor": "white",
        "linewidth": 0.25
    }
)
pp.fig.suptitle("Pair Plot by Heart-Disease Class (a1p2)", y=1.01)
pp.savefig(outpath("pairplot.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
###############################################################################
# Saved Outputs and Problem 1 Conclusion                                      #
###############################################################################
# Print the list of files written to the output folder so the figures and tables needed for the
# report are easy to locate.
print("Saved to", OUTPUT_DIR, ":")
for f in ["corr_heatmap_signed.png",
          "correlation_matrix_signed.csv",
          "correlation_matrix_abs.csv",
          "correlation_with_target.csv",
          "cov_heatmap_signed.png",
          "covariance_matrix_signed.csv",
          "covariance_matrix_abs.csv",
          "covariance_with_target.csv",
          "pairplot.png"]:
    print("  -", f)

# Store the required management-style conclusion in one variable so it is easy to reuse in the report.
# textwrap.fill() only controls how the paragraph displays on the screen.
conclusion = (
    "The correlation analysis shows that several variables have meaningful relationships with the "
    "heart disease outcome a1p2, where a1p2 = 2 represents the presence of heart disease. The "
    "strongest variables related to the target are thal, nmvcf, eia, mhr, opst, and cpt. The "
    "variable mhr has a negative relationship with a1p2, meaning higher maximum heart rate is "
    "associated with lower heart disease presence in this dataset. The strongest predictor-to-predictor "
    "relationship is between dests and opst, which suggests these two variables are not independent "
    "and carry related information. Overall, the data contains several moderate relationships with "
    "the target variable, so classification models should be able to learn useful patterns for "
    "predicting heart disease."
)

print("\nProblem 1 Conclusion Paragraph:\n")
print(textwrap.fill(conclusion, width=95))


