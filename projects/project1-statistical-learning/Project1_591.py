# %%
###############################################################################
# EEE 591 - Ensemble Learning Assignment                                      #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 591: Python for Rapid Engineering Solutions                     #
# Assignment: HW591 - Ensemble Learning Extension of Project 1                #
# Topic: Heart Disease Prediction Using Majority-Vote Ensembles               #
# Date: June 6, 2026 (Africa/Kigali)                                          #
#                                                                             #
# Note: I did not use AI. I used my own previous Project 1 Problem 2 code     #
# from Spring 2026 and modified it for the EEE591 ensemble assignment.        #
#                                                                             #
# Project Purpose:                                                            #
#   - Reuse the same train/test split from Project 1 Problem 2                #
#   - Reuse the same six classification methods from Project 1 Problem 2      #
#   - Rank the six methods by test accuracy only                              #
#   - Build majority-vote ensembles using the top 3, top 4, and top 5 models  #
#   - Evaluate whether ensemble voting improves test accuracy                 #
#                                                                             #
# Project Constraints Applied Here:                                           #
#   - Use test accuracy, not combined accuracy                                #
#   - Do not change the Project 1 model settings                              #
#   - Keep all features from heart1.csv                                       #
#   - Do not use PCA or remove features                                       #
#   - Print individual model accuracies                                       #
#   - Print ensemble accuracies for top 3, top 4, and top 5 methods          #
#   - State whether 4-method ties are counted as Yes or No                    #
#                                                                             #
# Documentation Consulted:                                                    #
#   - scikit-learn Pipeline / StandardScaler                                  #
#   - scikit-learn classifiers used in Project 1 Problem 2                    #
#   - numpy.where for majority-vote thresholding                              #
#   - pandas DataFrame sorting and reporting                                  #
###############################################################################

# %%
###############################################################################
# Imports                                                                     #
###############################################################################
import numpy as np                                     # numerical operations and arrays
import pandas as pd                                    # data handling with DataFrames
from sklearn.model_selection import train_test_split   # split the data into train and test sets
from sklearn.pipeline import Pipeline                  # bundle scaling + model (clean workflow)
from sklearn.preprocessing import StandardScaler       # standardize the scale-sensitive models
from sklearn.metrics import accuracy_score              # scoring metric required by the assignment
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# %%
###############################################################################
# Constants and Experiment Settings                                            #
###############################################################################
# Keep the setup aligned with Project 1 so this assignment is a true extension
# of the earlier work.
DATA_PATH    = "heart1.csv"   # dataset file used in Project 1
TARGET       = "a1p2"         # target column: 1 = no heart disease, 2 = heart disease
TEST_SIZE    = 0.30           # 70% train / 30% test split
RANDOM_STATE = 0              # fixed seed for reproducibility

# %%
###############################################################################
# Voting Helper Function                                                      #
###############################################################################
# The homework uses hard voting with labels 1 and 2. Each model contributes one
# predicted class label per test sample, and the labels are summed elementwise.
# The midpoint threshold converts the sums back into class labels.
def ensemble_vote(selected_methods, predictions, y_true, thresh, tie_counts_as_yes=None):
    # Build an unweighted hard-voting ensemble from stored test predictions.
    # Each selected model contributes one predicted class-label array.
    sum_of_methods = np.zeros(len(y_true), dtype=int)

    for method in selected_methods:
        sum_of_methods += predictions[method]

    if tie_counts_as_yes is None:
        results = np.where(sum_of_methods > thresh, 2, 1)
    elif tie_counts_as_yes:
        results = np.where(sum_of_methods >= thresh, 2, 1)
    else:
        results = np.where(sum_of_methods > thresh, 2, 1)

    acc = accuracy_score(y_true, results)
    return results, acc, sum_of_methods

# %%
###############################################################################
# Load the Dataset and Do Basic Inspection                                     #
###############################################################################
# Read the heart-disease dataset from CSV into a pandas DataFrame.
df = pd.read_csv(DATA_PATH)

# Show the overall size of the dataset.
print("Dataset shape (rows, cols):", df.shape)

# Show all column names so we can verify the target and feature fields.
print("Columns:", list(df.columns))

# Print the target distribution.
# This is useful because class imbalance can affect both stratification and accuracy.
print("\nTarget value counts:")
print(df[TARGET].value_counts())

# Separate inputs (features) from output (target).
X = df.drop(columns=[TARGET])
y = df[TARGET]

# %%
###############################################################################
# Train / Test Split                                                          #
###############################################################################
# Use the same split logic as Project 1 so the individual and ensemble results
# remain directly comparable.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Print the resulting partition sizes.
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# %%
###############################################################################
# Perceptron Pipeline                                                         #
###############################################################################
# Why scaling is included:
# Perceptron is sensitive to feature magnitudes, so scaling helps prevent
# variables with large numeric ranges from dominating the updates.
perceptron_model = (
    "Perceptron",
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", Perceptron(
            eta0=0.01,
            alpha=0.001,
            penalty="l2",
            max_iter=2000,
            tol=1e-3,
            random_state=RANDOM_STATE
        ))
    ])
)

# %%
###############################################################################
# Logistic Regression Pipeline                                                #
###############################################################################
# Why scaling is included:
# Logistic Regression often performs more stably when numeric features are scaled.
logistic_model = (
    "Logistic Regression",
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=0.1,
            solver="liblinear",
            max_iter=5000,
            random_state=RANDOM_STATE
        ))
    ])
)

# %%
###############################################################################
# Support Vector Machines Pipeline                                            #
###############################################################################
# Why scaling is included:
# SVM is very sensitive to feature scale, especially with a linear boundary.
svm_model = (
    "Support Vector Machines",
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="linear",
            C=0.01,
            random_state=RANDOM_STATE
        ))
    ])
)

# %%
###############################################################################
# Decision Tree Pipeline                                                      #
###############################################################################
# Why no scaler is included:
# Tree-based methods split data by thresholds and do not depend on feature scale
# in the same way that distance-based or linear-margin methods do.
decision_tree_model = (
    "Decision Tree",
    Pipeline([
        ("model", DecisionTreeClassifier(
            criterion="gini",
            max_depth=3,
            min_samples_leaf=10,
            random_state=RANDOM_STATE
        ))
    ])
)

# %%
###############################################################################
# Random Forest Pipeline                                                      #
###############################################################################
# Why no scaler is included:
# Random Forest is also tree-based, so scaling is not essential for its splits.
random_forest_model = (
    "Random Forest",
    Pipeline([
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
)

# %%
###############################################################################
# K-Nearest Neighbor Pipeline                                                 #
###############################################################################
# Why scaling is included:
# KNN is distance-based, so unscaled features can distort the neighbor search.
knn_model = (
    "K-Nearest Neighbor",
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=33,
            p=1
        ))
    ])
)

# %%
###############################################################################
# Assemble the Model List                                                     #
###############################################################################
# Each item is a tuple: (display_name, pipeline_object)
models = [
    perceptron_model,
    logistic_model,
    svm_model,
    decision_tree_model,
    random_forest_model,
    knn_model
]

# Display the completed model list.
models

# %%
###############################################################################
# Train Each Model, Predict on the Test Set, and Store Results                #
###############################################################################
# This is the core evaluation loop for the individual classifiers.
# rows will collect the summary accuracy results for later ranking.
# predictions will store each model's y_pred array so the ensemble can vote later.
rows = []
predictions = {}

for name, model in models:
    # Fit the current model using only the training data.
    model.fit(X_train, y_train)

    # Predict class labels for the unseen test set.
    y_pred = model.predict(X_test)

    # Compute test-set accuracy.
    acc = accuracy_score(y_test, y_pred)

    # Save the prediction array so it can be used later for ensemble voting.
    predictions[name] = y_pred

    # Save the model name and its test accuracy for the summary table.
    rows.append({
        "Method": name,
        "Accuracy": acc
    })

    # Print the individual model result required by the homework.
    print(f"{name}: {acc:.4f}")

# %%
###############################################################################
# Build a Sorted Results Table                                                #
###############################################################################
# Sorting by test accuracy makes it easy to identify the top 3, top 4, and top 5.
results_df = pd.DataFrame(rows).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

# Print the full summary table.
print("\nSummary Table (sorted by test Accuracy):")
print(results_df.to_string(index=False))

# %%
###############################################################################
# Extract the Ranked Method Names                                             #
###############################################################################
# These slices directly support the three homework ensemble steps.
ranked_methods = results_df["Method"].tolist()

top3 = ranked_methods[:3]
top4 = ranked_methods[:4]
top5 = ranked_methods[:5]

print("Top 3 methods:", top3)
print("Top 4 methods:", top4)
print("Top 5 methods:", top5)

# %%
###############################################################################
# Ensemble Step 1: Top 3 Methods                                              #
###############################################################################
# For 3 methods:
# - minimum possible vote sum = 3
# - maximum possible vote sum = 6
# - midpoint threshold = 4.5
#
# Any summed vote greater than 4.5 is classified as class 2.
# Otherwise it is classified as class 1.
ensemble3, acc3, sum3 = ensemble_vote(
    selected_methods=top3,
    predictions=predictions,
    y_true=y_test,
    thresh=4.5
)

print("Ensemble with three methods:", f"{acc3:.4f}")

# %%
###############################################################################
# Ensemble Step 2: Top 4 Methods                                              #
###############################################################################
# For 4 methods:
# - minimum possible vote sum = 4
# - maximum possible vote sum = 8
# - midpoint threshold = 6
#
# A vote sum of exactly 6 means:
# - two models voted for class 1
# - two models voted for class 2
#
# This notebook chooses:
# tie_counts_as_yes = False
# which means a midpoint tie is counted as class 1 ("No").
tie_counts_as_yes = False

ensemble4, acc4, sum4 = ensemble_vote(
    selected_methods=top4,
    predictions=predictions,
    y_true=y_test,
    thresh=6,
    tie_counts_as_yes=tie_counts_as_yes
)

# Convert the boolean tie rule into a printable Yes/No message.
tie_message = "Yes" if tie_counts_as_yes else "No"

print("For 4 methods, ties counted as Yes or No:", tie_message)
print("Tie happens when the vote sum equals 6.")
print("Ensemble with four methods:", f"{acc4:.4f}")

# %%
###############################################################################
# Ensemble Step 3: Top 5 Methods                                              #
###############################################################################
# For 5 methods:
# - minimum possible vote sum = 5
# - maximum possible vote sum = 10
# - midpoint threshold = 7.5
#
# Because 7.5 is not an integer, there is no exact midpoint tie.
ensemble5, acc5, sum5 = ensemble_vote(
    selected_methods=top5,
    predictions=predictions,
    y_true=y_test,
    thresh=7.5
)

print("Ensemble with five methods:", f"{acc5:.4f}")

# %%
###############################################################################
# Final Performance Summary                                                    #
###############################################################################
# The first row of the sorted table is the best individual model.
best_row = results_df.iloc[0]
best_method = best_row["Method"]
best_acc = best_row["Accuracy"]

print("Best individual method:", best_method, f"{best_acc:.4f}")
print("Ensemble with three methods:", f"{acc3:.4f}")
print("For 4 methods, ties counted as Yes or No:", tie_message)
print("Ensemble with four methods:", f"{acc4:.4f}")
print("Ensemble with five methods:", f"{acc5:.4f}")

# %%
###############################################################################
# Conclusion                                                                  #
###############################################################################
# Turn the raw accuracy numbers into design conclusions about whether
# adding more models helped, hurt, or changed nothing.
print("Final comparison conclusion:")

if acc3 > best_acc:
    print("The 3-method ensemble improved over the best individual method.")
elif acc3 == best_acc:
    print("The 3-method ensemble matched the best individual method.")
else:
    print("The 3-method ensemble did not improve over the best individual method.")

if acc4 > acc3:
    print("Adding the 4th best method improved the ensemble.")
elif acc4 == acc3:
    print("Adding the 4th best method did not change the ensemble accuracy.")
else:
    print("Adding the 4th best method reduced the ensemble accuracy.")

if acc5 > acc4:
    print("Adding the 5th best method improved the ensemble.")
elif acc5 == acc4:
    print("Adding the 5th best method did not change the ensemble accuracy.")
else:
    print("Adding the 5th best method reduced the ensemble accuracy.")

# %%
###############################################################################
# Report-Ready Summary and Saved Table                                        #
###############################################################################
# Save the comparison table so it can be inserted into the written submission
# if needed. This keeps the notebook output aligned with the final report.
results_path = "project1_591_ensemble_results.csv"
results_df.to_csv(results_path, index=False)

print("Saved results table to:", results_path)
print("Use test accuracy only when discussing the ranking and ensemble steps.")


