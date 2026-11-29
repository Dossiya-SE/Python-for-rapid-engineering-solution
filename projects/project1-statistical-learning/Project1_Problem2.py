# %%
###############################################################################
# Project 1 - Problem 2                                                       #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 591: Python for Rapid Engineering Solutions                     #
# Assignment: Project 1 - Problem 2 (Model Training and Selection)            #
# Topic: Heart Disease Prediction with Six Classifiers                        #
# Date: February 18, 2026 (Africa/Kigali)                                     #
#                                                                             #
# Academic Integrity Statement:                                               #
#  I did not use AI. I used my own previous Spring 2026 semester code         #
#  and made modifications for this assignment.                                #
#                                                                             #
# Project constraints applied here:                                           #
#   - Keep ALL features; do not eliminate predictors                          #
#   - Do not use PCA                                                          #
#   - Split the data into training and testing datasets                       #
#   - Train all six required classifiers                                      #
#   - Print accuracies as decimals, not percentages                           #
#   - Print each model in the required Results block format                   #
#   - Use the best parameters found previously; search code is excluded       #
#                                                                             #
# Note: Combined Accuracy = accuracy over train + test together.              #
#       It includes the training rows, so it can flatter the score.           #
###############################################################################

# %%
###############################################################################
# Imports                                                                     #
###############################################################################
import os                                               # file and folder handling for saved outputs
import textwrap                                         # wrap the final written paragraph for readability
import numpy as np                                      # numerical operations and arrays
import pandas as pd                                     # data handling with DataFrames

from sklearn.model_selection import train_test_split    # create the train/test split
from sklearn.model_selection import cross_val_score     # estimate model stability on training data
from sklearn.model_selection import StratifiedKFold     # preserve class balance in CV folds
from sklearn.pipeline import Pipeline                   # bundle scaling + model without data leakage
from sklearn.preprocessing import StandardScaler        # standardize scale-sensitive models
from sklearn.metrics import accuracy_score              # compute accuracy in decimal form
from sklearn.metrics import confusion_matrix            # show prediction errors for the best model
from sklearn.metrics import classification_report       # precision / recall / f1 report

from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# %%
###############################################################################
# Configuration                                                               #
###############################################################################
# Central settings are kept in one place so the code is easy to rerun and audit.
# RANDOM_STATE is fixed so the split, cross-validation folds, and stochastic models are reproducible.
DATA_PATH    = "heart1.csv"       # dataset, expected in the same folder as this notebook
TARGET       = "a1p2"             # outcome column: 1 = absence, 2 = presence of heart disease
TEST_SIZE    = 0.30               # 70% training data and 30% testing data
RANDOM_STATE = 0                  # fixed seed used everywhere for reproducible results
OUTPUT_DIR   = "problem2_outputs" # folder for the comparison table and any saved outputs

os.makedirs(OUTPUT_DIR, exist_ok=True)

def outpath(name):
    # Return a full output path inside OUTPUT_DIR, so every saved file is organized in one folder.
    return os.path.join(OUTPUT_DIR, name)

# %%
###############################################################################
# Load Data (Keep ALL Features)                                               #
###############################################################################
# Read the heart database and separate predictors from the outcome. All 13 input features are kept
# exactly as required by the project. The feature relationships found in Problem 1 are used only for
# discussion; they are NOT used to eliminate variables or create PCA components.
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=[TARGET])   # all 13 predictor variables
y = df[TARGET]                  # outcome variable, kept in its original 1/2 coding

# %%
###############################################################################
# Verify the Data                                                             #
###############################################################################
# Confirm that the file loaded correctly, that there are no missing cells, and that the two target
# classes are not severely imbalanced. This supports using stratified splitting and decimal accuracy
# as the main comparison metric.
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Class balance:")
print(y.value_counts().to_string())

# %%
###############################################################################
# Train / Test Split                                                          #
###############################################################################
# Create one fixed train/test split and reuse it for every model, so the comparison is fair.
# stratify=y keeps the class ratio close to the original 150/120 balance in both subsets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

# %%
###############################################################################
# Model Specifications                                                        #
###############################################################################
# Each tuple contains the printed model name, the classifier with the selected parameters, and a
# scaling flag. The parameter-search code is intentionally not included because the assignment asks
# for the final code using the best parameters found, not the code used to search for them.
#
# Scaling is used for Perceptron, Logistic Regression, SVM, and KNN because their optimization or
# distance calculations are affected by feature scale. Decision Tree and Random Forest are not scaled
# because they split features using thresholds and are not sensitive to measurement units in the same way.
specs = [
    ("Perceptron",
     Perceptron(
         eta0=0.01,
         alpha=0.001,
         penalty="l2",
         max_iter=2000,
         tol=1e-3,
         random_state=RANDOM_STATE
     ), True),

    ("Logistic Regression",
     LogisticRegression(
         C=0.1,
         solver="liblinear",
         max_iter=5000,
         random_state=RANDOM_STATE
     ), True),

    ("Support Vector Machines",
     SVC(
         kernel="linear",
         C=0.01,
         probability=True,
         random_state=RANDOM_STATE
     ), True),

    ("Decision Tree",
     DecisionTreeClassifier(
         criterion="gini",
         max_depth=3,
         min_samples_leaf=10,
         random_state=RANDOM_STATE
     ), False),

    ("Random Forest",
     RandomForestClassifier(
         n_estimators=200,
         max_depth=3,
         min_samples_leaf=5,
         random_state=RANDOM_STATE,
         n_jobs=-1
     ), False),

    ("K-Nearest Neighbor",
     KNeighborsClassifier(
         n_neighbors=33,
         p=1
     ), True),
]

# %%
###############################################################################
# Pipeline Factory                                                            #
###############################################################################
# Build a Pipeline for each model. When scaling is needed, StandardScaler is placed inside the
# pipeline so the scaler is fit only on training data. This prevents information from the test set
# from leaking into the model.
def build_pipeline(estimator, scale):
    steps = [("scaler", StandardScaler())] if scale else []
    steps.append(("clf", estimator))
    return Pipeline(steps)

# %%
###############################################################################
# Prediction Confidence Helper                                                #
###############################################################################
# The scenario asks for prediction confidence. If a model provides predicted class probabilities,
# use the largest class probability as the confidence. If a model does not provide probabilities,
# convert the decision-function score to a 0-to-1 value with a sigmoid and use the larger side.
def confidence(model, X_data):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_data).max(axis=1)

    score = model.decision_function(X_data)
    probability = 1.0 / (1.0 + np.exp(-score))
    return np.maximum(probability, 1.0 - probability)

# %%
###############################################################################
# Cross-Validation Setup                                                      #
###############################################################################
# Cross-validation is run on the training set only. This gives an additional stability check without
# touching the held-out test set. Stratified folds preserve the class balance inside each fold.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# %%
###############################################################################
# Train, Evaluate, and Print Required Format                                  #
###############################################################################
# Train all six models on the same training data and evaluate them using the same test data.
# Accuracy is printed as a decimal, not a percentage. Combined Accuracy is computed on all rows
# after the model has been trained, so it includes the training rows and is expected to look better.
fitted = {}
rows = []

for name, estimator, scale in specs:
    model = build_pipeline(estimator, scale)

    cv_mean = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    fitted[name] = model

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_combined_pred = model.predict(X)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    combined_acc = accuracy_score(y, y_combined_pred)
    mean_confidence = float(np.nanmean(confidence(model, X_test)))

    print(f"{name} Results:")
    print(f"    Accuracy: {test_acc:.2f}")
    print(f"    Combined Accuracy: {combined_acc:.2f}\n")

    rows.append({
        "Method": name,
        "Accuracy": round(test_acc, 2),
        "Combined Accuracy": round(combined_acc, 2),
        "CV Mean": round(cv_mean, 2),
        "Train-Test Gap": round(train_acc - test_acc, 2),
        "Confidence": round(mean_confidence, 2)
    })

# %%
###############################################################################
# Comparison Table                                                            #
###############################################################################
# Put all model results into one table, sorted by test accuracy. This is the table to use in the
# written report. It is also saved as a CSV file so it can be copied into the final PDF report.
results = pd.DataFrame(rows).sort_values(
    by=["Accuracy", "CV Mean"],
    ascending=False
).reset_index(drop=True)

print(results.to_string(index=False))
results.to_csv(outpath("problem2_model_results.csv"), index=False)
print("\nSaved results table to:", outpath("problem2_model_results.csv"))

# %%
###############################################################################
# Select the Best Method                                                      #
###############################################################################
# The assignment asks us to choose the best method based on the prediction results. The first basis
# is test accuracy. If several models tie, choose the one with stronger generalization behavior,
# smaller train-test gap, higher CV mean, and clearer interpretability for a medical decision aid.
leaders = results[results["Accuracy"] == results["Accuracy"].max()]["Method"].tolist()

if "Logistic Regression" in leaders:
    best_name = "Logistic Regression"
else:
    best_name = results.iloc[0]["Method"]

best = fitted[best_name]

print("Top-accuracy leaders:", leaders)
print("Selected best method:", best_name)

# %%
###############################################################################
# Confusion Matrix and Classification Report                                  #
###############################################################################
# Show detailed results for the selected best model. In the confusion matrix, rows are true classes
# and columns are predicted classes. For a diagnostic tool, recall for class 2 matters because it
# measures how many real disease cases are correctly detected.
best_predictions = best.predict(X_test)

print("Confusion Matrix for", best_name)
print(confusion_matrix(y_test, best_predictions))

print("\nClassification Report for", best_name)
print(classification_report(y_test, best_predictions, digits=2, zero_division=0))

# %%
###############################################################################
# Saved Outputs and Problem 2 Conclusion                                      #
###############################################################################
# Print the saved output file and a short report-style conclusion paragraph. The paragraph is based
# directly on the selected best model and the numerical comparison table.
print("Saved to", OUTPUT_DIR, ":")
print("  - problem2_model_results.csv")

best_row = results[results["Method"] == best_name].iloc[0]
# Conclusion is written as one long string, so it can be easily copied into the final PDF report. 
# The textwrap.fill() function is used when printing to control how the paragraph wraps on the screen.
conclusion = (
    f"The six classifiers were trained and evaluated using the same stratified training/test split "
    f"while keeping all 13 input features. Based on the test accuracy comparison, {best_name} was "
    f"selected as the best method, with a test accuracy of {best_row['Accuracy']:.2f} and a combined "
    f"accuracy of {best_row['Combined Accuracy']:.2f}. The cross-validation mean and train-test gap "
    f"were also checked to avoid choosing a model that only fits the training data well. Overall, the "
    f"results show that the heart disease dataset contains useful predictive structure, and {best_name} "
    f"gives the strongest balance of accuracy, generalization, and practical interpretation for this database."
)

print("\nProblem 2 Conclusion Paragraph:\n")
print(textwrap.fill(conclusion, width=95))


