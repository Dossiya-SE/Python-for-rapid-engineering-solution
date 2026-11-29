# %%
###############################################################################
# Project 2 - Mine Versus Rock (Sonar)                                        #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 591: Python for Rapid Engineering Solutions                     #
# Assignment: Project 2 (PCA + Neural Network for Sonar Classification)       #
# Topic: Principal Component Analysis with MLPClassifier                      #
# Date: March 2, 2026 (Africa/Kigali)                                         #
#                                                                             #
# Academic Integrity Statement:                                               #
#   I did not use AI. I used my own code from Spring 2026 semester            #
#   and made modifications for this project.                                  #
#                                                                             #
# Documentation Consulted:                                                    #
#   - sklearn.decomposition.PCA                                               #
#   - sklearn.neural_network.MLPClassifier                                    #
#   - sklearn.metrics.confusion_matrix                                        #
###############################################################################



# %%
###############################################################################
# Imports                                                                     #
###############################################################################
from warnings import filterwarnings              # suppress convergence warnings
filterwarnings("ignore")
import numpy as np                               # numerical operations and arrays
import pandas as pd                              # data handling with DataFrames
import matplotlib.pyplot as plt                  # creating and saving figures
from sklearn.model_selection import train_test_split    # split data into train/test
from sklearn.preprocessing import StandardScaler        # standardize features (zero mean, unit variance)
from sklearn.decomposition import PCA                   # Principal Component Analysis for dimensionality reduction
from sklearn.neural_network import MLPClassifier        # Multi-Layer Perceptron neural network
from sklearn.metrics import accuracy_score, confusion_matrix   # model evaluation metrics



# %%
###############################################################################
# Configuration                                                               #
###############################################################################
# All tunable settings are kept here in one place so that nothing is hard-coded
# deeper in the code. The project requires sweeping PCA components from 1 to 60,
# training on 70% of the data and testing on 30%, and evaluating with a neural network.
DATAFILE = "sonar_all_data_2.csv"    # sonar dataset: 60 features + target label
N_FEATURES = 60                      # number of sonar frequency-band energy measurements
TEST_SIZE = 0.3                      # 70% train / 30% test split
SPLIT_SEED = 0                       # fixed seed for reproducible train-test split
MODEL_SEED = 42                      # fixed seed for reproducible MLP weight initialization
MIN_COMPONENTS = 1                   # start PCA sweep at 1 component
MAX_COMPONENTS = 60                  # end at 60 (full dimensionality)

# Output flags: control whether the accuracy plot is saved, displayed, or both.
SAVE_PLOT = True
SHOW_PLOT = False
PLOT_FILE = "proj2_accuracy_vs_components.png"   # filename for the accuracy-vs-components figure

# The project asks whether random seed choice affects results. Setting this flag to
# True runs the PCA sweep across multiple MLP random seeds to quantify initialization
# sensitivity while keeping the data split and PCA fixed.
RUN_SEED_STUDY = True
SEED_STUDY_N = 10                    # number of different random seeds to test

# MLP hyperparameters. The project suggests a baseline; we use (100,) for a single
# hidden layer with logistic activation because the sonar data is bounded spectral
# energy and sigmoid produces stable gradients. Adam adapts learning rates per
# parameter for faster convergence on this 60-feature dataset.
MLP_PARAMS = dict(
    hidden_layer_sizes=(100,),       # one hidden layer with 100 neurons
    activation="logistic",           # sigmoid: smooth gradients for bounded data
    solver="adam",                   # adaptive per-parameter learning rates
    alpha=1e-5,                      # light L2 regularization to prevent overfitting
    tol=1e-4,                        # convergence tolerance
    max_iter=2000,                   # sufficient iterations for sigmoid to converge
)



# %%
###############################################################################
# Load Data                                                                   #
###############################################################################
# The sonar dataset contains 208 observations. Columns 0 through 59 are the
# 60 numerical sonar features. Column 60 is the numeric target label
# (1=rock, 2=mine), and column 61 is the text target label ("R"/"M").
# This code uses only columns 0-59 as features and column 60 as the target.
df = pd.read_csv(DATAFILE, header=None)

print("Shape:", df.shape)
df.head()



# %%
###############################################################################
# Check: Summary Statistics                                                   #
###############################################################################
# describe() reports count, mean, standard deviation, min, quartiles and max
# for each feature. This gives a first look at the scale and distribution of the
# 60 sonar measurements before standardization.
df.describe()



# %%
###############################################################################
# Check: Missing Values                                                       #
###############################################################################
# isna() marks each empty/NaN cell as True and .sum().sum() counts them across
# the entire DataFrame. A result of zero confirms the dataset is complete, so no
# imputation is needed before standardization and PCA.
print("Total missing values:", df.isnull().sum().sum())



# %%
###############################################################################
# Data Loader                                                                 #
###############################################################################
# Define a function to load and preprocess the sonar CSV. It extracts columns
# 0 through 59 as numeric features and uses column 60 as the target label.
# Column 61 contains the equivalent text label, but it is not used as an input
# feature. This avoids feeding the output label into the model as an input.
def load_data(filename):
    df = pd.read_csv(filename, header=None)

    if df.shape[1] < N_FEATURES + 1:
        raise ValueError("Expected at least %d columns, got %d." % (N_FEATURES + 1, df.shape[1]))

    # Extract the first 60 columns as the feature matrix and force numeric conversion.
    X = df.iloc[:, :N_FEATURES].apply(pd.to_numeric, errors="raise").values
    y_raw = df.iloc[:, N_FEATURES]   # column 60: target (1=rock, 2=mine or "R"/"M")

    # Attempt to read labels as numeric first (1=rock, 2=mine).
    y = pd.to_numeric(y_raw, errors="coerce")
    if y.isna().any():
        # If numeric conversion produced NaN, fall back to text labels "R" and "M".
        s = y_raw.astype(str).str.strip().str.upper()
        if set(s.unique()) == {"R", "M"}:
            y = s.map({"R": 1, "M": 2}).astype(int)
        else:
            raise ValueError("Unrecognized labels in column %d." % N_FEATURES)
    else:
        y = y.astype(int)

    return X, y.values



# %%
###############################################################################
# Verify: Shapes and Labels                                                   #
###############################################################################
# Load the data and confirm that the feature matrix has the expected shape
# (208 rows, 60 columns) and that the target is correctly encoded.
X, y = load_data(DATAFILE)
print("X shape:", X.shape)
print("y shape:", y.shape)



# %%
###############################################################################
# Verify: Class Distribution                                                  #
###############################################################################
# Count how many observations belong to each class. An approximately balanced
# split (rocks vs. mines) justifies using accuracy as the primary evaluation
# metric and confirms that stratification will work well.
unique, counts = np.unique(y, return_counts=True)
print("Class distribution:", dict(zip(unique, counts)))



# %%
###############################################################################
# Train / Test Split (stratified, fixed seed)                                 #
###############################################################################
# Split the data into 70% training and 30% testing. stratify=y preserves the
# rock-to-mine ratio in both sets; random_state=0 makes the split reproducible.
# The project asks us to use 70% for training and 30% for testing.
X, y = load_data(DATAFILE)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
)

# Optional debug check used to count rocks and mines in the test set and verify
# the row interpretation of the confusion matrix later (rock=1, mine=2).
# This is fully commented out for final submission, as requested in the project hint.
# rocks = 0
# mines = 0
# for obj in y_test:
#     if obj == 2:
#         mines += 1
#     else:
#         rocks += 1
# print("rocks", rocks, "   mines", mines)



# %%
###############################################################################
# Verify: Split Shapes                                                        #
###############################################################################
# Print shapes after the split to confirm dimensions before standardization.
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)



# %%
###############################################################################
# Standardize Features                                                        #
###############################################################################
# Standardize the 60 sonar features to zero mean and unit variance. The scaler
# is fit ONLY on the training data to prevent data leakage (the test set must
# remain unseen during preprocessing). The learned mean and scale are then
# applied to both training and test sets. Standardization is required before PCA
# because PCA is variance-based and sensitive to feature scales.
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)



# %%
###############################################################################
# Principal Component Analysis (PCA)                                          #
###############################################################################
# Fit PCA on the standardized training data only, then transform both sets.
# This is critical: fitting PCA on the full dataset would leak test-set
# structure into the training process. PCA projects the 60 standardized
# features into 60 orthogonal components ordered by explained variance.
# We compute all 60 components here so we can sweep k=1..60 downstream.
pca = PCA(n_components=MAX_COMPONENTS)
Z_train = pca.fit_transform(X_train_std)
Z_test = pca.transform(X_test_std)



# %%
###############################################################################
# PCA Component Sweep Function                                                #
###############################################################################
# Define a function that trains an MLPClassifier on the top k principal
# components for k = 1..max_k and records test accuracy for each. It tracks
# the best k, the best accuracy, and the predictions made at that k. This is
# the core of the project: determining how many PCA components are needed
# for optimal mine-vs-rock classification.
def sweep_components(Z_train, Z_test, y_train, y_test, model_seed, max_k, verbose=True):
    ks = np.arange(1, max_k + 1)
    accs = np.zeros(len(ks), dtype=float)

    best_k = 1
    best_acc = -1.0
    best_pred = None

    if verbose:
        print("k\taccuracy")

    for i, k in enumerate(ks):
        model = MLPClassifier(random_state=model_seed, **MLP_PARAMS)
        model.fit(Z_train[:, :k], y_train)

        y_pred = model.predict(Z_test[:, :k])
        acc = accuracy_score(y_test, y_pred)

        accs[i] = acc
        if verbose:
            print("%2d\t%.4f" % (k, acc))

        # Strict comparison with tolerance avoids floating-point ties.
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_k = int(k)
            best_pred = y_pred.copy()

    return ks, accs, best_k, float(best_acc), best_pred



# %%
###############################################################################
# Run the PCA Sweep (k = 1 to 60)                                             #
###############################################################################
# Execute the component sweep. This produces the table of k versus test
# accuracy required by the project and identifies the optimal number of
# components.
ks, accs, best_k, best_acc, best_pred = sweep_components(
    Z_train, Z_test, y_train, y_test,
    model_seed=MODEL_SEED,
    max_k=MAX_COMPONENTS,
    verbose=True
)

print("\nmax_accuracy = %.4f" % best_acc)
print("k_for_max_accuracy = %d" % best_k)



# %%
###############################################################################
# Best Model: Error Analysis                                                  #
###############################################################################
# Report the number of misclassified samples and the final accuracy for the
# best-performing model (the one with the optimal number of PCA components).
print("\nNumber in test", len(y_test))
print("Misclassified samples:", int((y_test != best_pred).sum()))
print("Accuracy: %.4f" % best_acc)



# %%
###############################################################################
# Best Model: Confusion Matrix                                                #
###############################################################################
# Print the confusion matrix for the best model. Label order is [rock=1, mine=2]
# so row 0 = actual rocks, row 1 = actual mines. The off-diagonal entries are
# the errors: false negatives (missed mines) are the most dangerous in the
# SeaView scenario because an undetected mine could destroy the submarine.
cm = confusion_matrix(y_test, best_pred, labels=[1, 2])
print("\nConfusion matrix (rows=actual, cols=predicted)")
print("Label order: [rock=1, mine=2]")
print(cm)



# %%
###############################################################################
# Plot: Accuracy vs. Number of PCA Components                                 #
###############################################################################
# Visualize how test accuracy changes as more principal components are retained.
# The expected shape is a rapid rise, a broad peak, and a gradual decline as
# later (low-variance) components add noise rather than signal. A vertical line
# marks the best k.
plt.figure(figsize=(10, 5))

plt.plot(ks, accs,
         marker="o",
         linewidth=1.2,
         color="green",
         label="Test accuracy")

plt.axvline(best_k,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Best k = {best_k}")

plt.xlabel("Number of PCA components (k)")
plt.ylabel("Test accuracy")
plt.title("Project 2: Test accuracy vs PCA components")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

if SAVE_PLOT:
    plt.savefig(PLOT_FILE, dpi=200)

if SHOW_PLOT:
    plt.show()
else:
    plt.close()



# %%
###############################################################################
# Seed Sensitivity Study Function                                             #
###############################################################################
# The project asks: "How much difference does [random seed] make?" This
# function repeats the k=1..60 sweep for multiple MLP random seeds while
# keeping the data split and PCA fixed, quantifying how sensitive the
# accuracy and best-k results are to weight initialization.
def seed_study(Z_train, Z_test, y_train, y_test, seeds):
    best_accs = []
    best_ks = []

    for s in seeds:
        _, accs_s, _, _, _ = sweep_components(
            Z_train, Z_test, y_train, y_test,
            model_seed=int(s),
            max_k=MAX_COMPONENTS,
            verbose=False
        )
        max_acc_s = float(accs_s.max())
        # Find all k values that achieve the maximum accuracy (within tolerance).
        ks_max_s = np.where(np.abs(accs_s - max_acc_s) < 1e-12)[0] + 1

        best_accs.append(max_acc_s)
        best_ks.append(int(ks_max_s.min()))
        print("model_seed=%2d  best_k=%2d  best_acc=%.4f" % (s, int(ks_max_s.min()), max_acc_s))

    best_accs = np.array(best_accs, dtype=float)
    best_ks = np.array(best_ks, dtype=int)

    print("mean(best_acc)=%.4f" % best_accs.mean())
    if len(best_accs) > 1:
        print("std(best_acc)=%.4f" % best_accs.std(ddof=1))
    uniq, cnt = np.unique(best_ks, return_counts=True)
    mode_k = int(uniq[np.argmax(cnt)])
    print("most_common_best_k=%d (count %d/%d)" % (mode_k, int(cnt.max()), len(best_ks)))




