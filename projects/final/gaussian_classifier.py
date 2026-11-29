# %%
################################################################################
# HW591 / EEE591 Final Project                                                 #
# Adaptive Controlled Chunked Gaussian Classifier                              #
#                                                                              #
# Name:        Dossiya Dakou                                                   #
# ASU ID: [redacted for public release]
# Date:        July 6, 2026                                                    #
# Topic:       Missing-Data Classification with Memory-Safe Chunking           #
#                                                                              #
# AI Usage:                                                                    #
# I used Claude AI and the code of the middle project for conceptual support,  #
# code organization,                                                           #
#  and explanation of missing-data methods.                                    #
# I reviewed, tested, and selected the final implementation based on project   #
# requirements.                                                                #
#                                                                              #
# Claude AI shared conversation link omitted for public release.
################################################################################

################################################################################
# Imports: Standard and Scientific Libraries                                   #
# These libraries support timing, memory cleanup, structured configuration,    #
# path handling, numerical computing, and Parquet chunk loading.               #
################################################################################

from __future__ import annotations  # allows modern type hints to work consistently

import gc                        # frees temporary arrays after each chunk
import time                      # measures runtime for each method
import warnings                  # suppresses expected NaN-mean warnings
from dataclasses import dataclass # stores project settings in clear containers
from pathlib import Path          # builds platform-safe file paths
from typing import Callable, Iterable, List, Optional, Sequence, Tuple  # type hints for readability

import numpy as np                # numerical arrays and Gaussian computations
import pyarrow.parquet as pq      # reads Parquet feature and label chunks


################################################################################
# Imports: Optional Dask Scheduler                                             #
# Dask is optional. If Dask is unavailable, the same classifier still runs     #
# with manual sequential chunk fallback.                                       #
################################################################################
try:
    import dask                  # optional task scheduler for controlled chunk execution
    from dask import delayed      # delays each chunk score as a small task
except ImportError:  # pragma: no cover
    dask = None                  # marks that Dask is unavailable
    delayed = None               # prevents delayed calls when Dask is missing

################################################################################
# Student Identity Variables                                                   #
# These variables are used by the required printed template output.            #
################################################################################
NAME = "Dossiya Dakou"            # required student name in terminal output
ASU_ID = "[redacted]"  # student identifier omitted for public release


# %% [markdown]
# ## Code Comment Guide
# 
# This notebook contains both Python comments and printed terminal comments.
# 
# - Python comments explain the code design and do not print during execution.
# - Printed comments are the three required paragraphs: imputation-based justification, imputation-free justification, and conclusion.
# - The missingness is MCAR, so the imputation-free explanation includes why observed-feature scoring is reasonable.
# 

# %%
################################################################################
# Project Configuration                                                        #
# The configuration centralizes dataset paths, dataset dimensions, memory      #
# limits, numerical constants, and execution controls.                         #
################################################################################

@dataclass(frozen=True)
class ProjectConfig:
    # Dataset folders. The final_dataset folder should be in the same folder
    # where this Python file is executed.
    DATASET_DIR: Path = Path("final_dataset")                  # root dataset folder
    TRAIN_DIR: Path = Path("final_dataset/train")              # training feature chunks folder
    TEST_DIR: Path = Path("final_dataset/test")                # testing feature chunks folder
    TRAIN_LABEL_PATH: Path = Path("final_dataset/train/labels_param.parquet")  # training labels file
    TEST_LABEL_PATH: Path = Path("final_dataset/test/labels_param.parquet")    # testing labels file

    LABEL_COLUMN: str = "class_label"      # label column name inside labels_param.parquet

    # Dataset structure from the assignment.
    N_FEATURES: int = 10_000               # total number of dataset features
    N_CHUNKS: int = 10                     # number of vertical feature chunks
    CHUNK_SIZE: int = 1_000                # number of features per chunk
    N_CLASSES: int = 100                   # total number of class labels
    TRAIN_ROWS: int = 70_000               # number of training samples
    TEST_ROWS: int = 30_000                # number of testing samples

    # Memory rule.
    MAX_ACTIVE_FEATURE_FRACTION: float = 0.25  # project memory rule: at most 25 percent active features

    # Architecture control.
    USE_DASK_IF_AVAILABLE: bool = True     # prefer Dask when installed and memory-safe
    MAX_PARALLEL_CHUNKS: int = 2           # controlled Dask parallelism: 2 chunks at a time

    # Numerical settings.
    EPSILON: float = 1e-6                  # variance floor to prevent division by zero
    DTYPE: type = np.float32               # compact dtype for feature matrices
    PARAM_DTYPE: type = np.float32         # compact dtype for means and variances
    SCORE_DTYPE: type = np.float64         # stable dtype for accumulated class scores

    # Row batching controls temporary matrix multiplication size during scoring.
    PREDICT_BATCH_SIZE: int = 2048         # rows scored per batch to limit temporary memory


CONFIG = ProjectConfig()                  # single shared project configuration


@dataclass(frozen=True)
class ChunkSpec:
    """Metadata for one vertical feature chunk."""

    index: int                             # chunk order from 0 to 9
    start: int                             # first feature index in this chunk
    end: int                               # ending feature index, exclusive

    @property
    def filename(self) -> str:
        return f"features_{self.start}_{self.end}.parquet"

# %%
################################################################################
# Chunking and Validation                                                      #
# These functions create chunk metadata and enforce control gates before heavy #
# computation begins.                                                          #
# The design never activates more than 25 percent of the total features at one #
# time.                                                                        #
################################################################################

def make_chunk_specs(config: ProjectConfig) -> List[ChunkSpec]:
    """Create the expected feature chunk descriptions."""

    if config.N_FEATURES % config.N_CHUNKS != 0:
        raise ValueError("N_FEATURES must be divisible by N_CHUNKS.")

    chunk_size = config.N_FEATURES // config.N_CHUNKS  # features per vertical partition
    if chunk_size != config.CHUNK_SIZE:
        raise ValueError("CHUNK_SIZE must equal N_FEATURES / N_CHUNKS.")

    return [
        ChunkSpec(index=i, start=i * chunk_size, end=(i + 1) * chunk_size)  # one chunk metadata record
        for i in range(config.N_CHUNKS)
    ]


def chunk_groups(items: Sequence[ChunkSpec], group_size: int) -> Iterable[List[ChunkSpec]]:
    """Yield small groups of chunk specs for controlled Dask execution."""

    for start in range(0, len(items), group_size):  # step through controlled chunk groups
        yield list(items[start:start + group_size])  # one Dask group below the memory limit


def max_allowed_active_features(config: ProjectConfig) -> int:
    """Convert the 25 percent active-feature rule into a feature count."""

    return int(config.N_FEATURES * config.MAX_ACTIVE_FEATURE_FRACTION)  # 10,000 * 0.25 = 2,500


def validate_manual_memory_rule(config: ProjectConfig) -> None:
    """Check that one manual chunk does not exceed the active-feature rule."""

    allowed_features = max_allowed_active_features(config)  # maximum features active in RAM
    if config.CHUNK_SIZE > allowed_features:
        raise MemoryError(
            f"Chunk size {config.CHUNK_SIZE} exceeds allowed active features "
            f"{allowed_features}."
        )


def validate_dask_parallelism(config: ProjectConfig) -> bool:
    """
    Return True if Dask controlled parallelism is safe.

    This is a gate, not an assumption. Dask is useful only if the chosen number
    of parallel chunks stays below the assignment feature-memory limit.
    """

    allowed_features = max_allowed_active_features(config)  # maximum features active in RAM
    active_features = config.MAX_PARALLEL_CHUNKS * config.CHUNK_SIZE  # Dask active feature count
    return active_features <= allowed_features  # True means controlled Dask is safe


def validate_label_metadata(path: Path, expected_metadata: dict[str, int]) -> None:
    """Validate important dataset metadata stored in the Parquet label file."""

    table = pq.read_table(path)              # read one Parquet feature chunk
    metadata = table.schema.metadata or {}   # dataset-generation metadata from file schema

    decoded_metadata = {                     # convert byte metadata to strings for comparison
        key.decode("utf-8"): value.decode("utf-8")
        for key, value in metadata.items()
    }

    for key, expected_value in expected_metadata.items():
        actual_value = decoded_metadata.get(key)  # metadata value stored in the file
        if actual_value != str(expected_value):
            raise ValueError(
                f"Metadata mismatch for {key} in {path}: "
                f"expected {expected_value}, got {actual_value}."
            )

    del table
    gc.collect()


def validate_environment(config: ProjectConfig, chunk_specs: List[ChunkSpec]) -> None:
    """
    Validate folders, files, metadata, and the baseline memory rule.

    This is a Six Sigma control gate. It prevents incorrect input structure from
    producing invalid accuracy or a hidden memory-rule violation.
    """

    if not config.DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {config.DATASET_DIR}")
    if not config.TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training folder not found: {config.TRAIN_DIR}")
    if not config.TEST_DIR.exists():
        raise FileNotFoundError(f"Testing folder not found: {config.TEST_DIR}")
    if not config.TRAIN_LABEL_PATH.exists():
        raise FileNotFoundError(f"Training labels not found: {config.TRAIN_LABEL_PATH}")
    if not config.TEST_LABEL_PATH.exists():
        raise FileNotFoundError(f"Testing labels not found: {config.TEST_LABEL_PATH}")

    expected_metadata = {                    # values expected from the project specification
        "N_FEATURES": config.N_FEATURES,
        "CHUNK_SIZE": config.CHUNK_SIZE,
        "N_CLASSES": config.N_CLASSES,
        "TRAIN_ROWS": config.TRAIN_ROWS,
        "TEST_ROWS": config.TEST_ROWS,
    }

    validate_label_metadata(config.TRAIN_LABEL_PATH, expected_metadata)
    validate_label_metadata(config.TEST_LABEL_PATH, expected_metadata)

    for spec in chunk_specs:                # manual path processes one chunk at a time
        train_path = config.TRAIN_DIR / spec.filename  # expected training chunk path
        test_path = config.TEST_DIR / spec.filename    # expected testing chunk path
        if not train_path.exists():
            raise FileNotFoundError(f"Missing training chunk: {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"Missing testing chunk: {test_path}")

    validate_manual_memory_rule(config)

# %%
################################################################################
# Memory-Safe Data Loading                                                     #
# These functions read labels and one feature chunk at a time, so the full     #
# 10,000-feature matrix is never loaded into RAM.                              #
################################################################################

def validate_labels(y: np.ndarray, name: str, expected_rows: int, config: ProjectConfig) -> None:
    """Validate label shape, row count, finite values, and class range."""

    if y.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional. Got shape {y.shape}.")
    if len(y) != expected_rows:
        raise ValueError(f"{name} row mismatch. Expected {expected_rows}, got {len(y)}.")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name} contains NaN or infinite labels.")
    if y.min() < 0 or y.max() >= config.N_CLASSES:
        raise ValueError(f"{name} contains labels outside 0 to {config.N_CLASSES - 1}.")


def validate_training_class_coverage(y_train: np.ndarray, config: ProjectConfig) -> None:
    """Training labels must cover all classes so all class means can be estimated."""

    unique_classes = np.unique(y_train)      # classes present in the training labels
    if len(unique_classes) != config.N_CLASSES:
        raise ValueError(
            f"Training labels should contain {config.N_CLASSES} classes, "
            f"but contain {len(unique_classes)}."
        )


def read_labels(path: Path, expected_rows: int, config: ProjectConfig) -> np.ndarray:
    """Read one label file. Test labels are used only for final accuracy."""

    table = pq.read_table(path, columns=[config.LABEL_COLUMN])  # load only the label column
    df = table.to_pandas()                  # convert Parquet table to pandas for label extraction

    if config.LABEL_COLUMN not in df.columns:
        raise KeyError(f"Missing label column: {config.LABEL_COLUMN}")

    y = df[config.LABEL_COLUMN].to_numpy().astype(np.int64, copy=False)  # label vector

    del table, df
    gc.collect()

    validate_labels(y, str(path), expected_rows, config)  # verify labels before modeling
    return y                                # return clean label vector


def validate_chunk_shape(X: np.ndarray, expected_rows: int, expected_features: int, name: str) -> None:
    """Validate one feature chunk after loading."""

    if X.ndim != 2:
        raise ValueError(f"{name} must be 2D. Got shape {X.shape}.")
    if X.shape[0] != expected_rows:
        raise ValueError(f"{name} row mismatch. Expected {expected_rows}, got {X.shape[0]}.")
    if X.shape[1] != expected_features:
        raise ValueError(f"{name} feature mismatch. Expected {expected_features}, got {X.shape[1]}.")


def read_feature_chunk(path: Path, expected_rows: int, config: ProjectConfig) -> np.ndarray:
    """
    Read exactly one 1,000-feature Parquet chunk.

    This is the memory boundary. The full 10,000-feature matrix is never
    materialized. Dask and manual execution both use this same safe loader.
    """

    table = pq.read_table(path)              # read one Parquet feature chunk
    df = table.to_pandas()                  # convert Parquet table to pandas for label extraction
    X = df.to_numpy(dtype=config.DTYPE, copy=True)  # current chunk matrix only

    del table, df
    gc.collect()

    validate_chunk_shape(X, expected_rows, config.CHUNK_SIZE, str(path))  # check chunk dimensions
    return X

# %%
################################################################################
# Numerical Utilities                                                          #
# These helpers handle missing values safely, apply leakage-safe mean filling, #
# and compute final classification accuracy.                                   #
################################################################################

def safe_nanmean_by_column(X: np.ndarray, config: ProjectConfig) -> np.ndarray:
    """Compute column means while ignoring NaNs, with a finite fallback."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        means = np.nanmean(X, axis=0, dtype=np.float64)  # column means using observed values only

    means = np.nan_to_num(means, nan=0.0, posinf=0.0, neginf=0.0)  # finite fallback for all-missing columns
    return means.astype(config.PARAM_DTYPE)  # compact parameter vector for later scoring


def fill_nan_with_column_means(
    X: np.ndarray,
    column_means: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """
    Mean-impute NaNs using precomputed training-column means.

    The loop is intentionally column-wise. It avoids creating large row-index
    and column-index arrays, which helps memory predictability.
    """

    X_filled = X.copy()                     # copy so the original chunk is not modified in place
    for j in range(X_filled.shape[1]):      # impute one feature column at a time
        column = X_filled[:, j]             # current feature column
        missing_mask = np.isnan(column)     # True where this feature is missing
        if np.any(missing_mask):
            column[missing_mask] = column_means[j]  # fill NaNs with training-column mean

    return X_filled.astype(config.DTYPE, copy=False)  # return complete chunk for filled method


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute validation accuracy."""

    if len(y_true) != len(y_pred):
        raise ValueError("Prediction length does not match label length.")
    return float(np.mean(y_true == y_pred))

# %%
################################################################################
# Gaussian Parameter Estimation                                                #
# The classifier estimates class means and pooled variances for diagonal       #
# Gaussian scoring.                                                            #
# The imputation-based path uses filled values; the imputation-free path uses  #
# observed values only.                                                        #
################################################################################

def compute_filled_class_means(X: np.ndarray, y: np.ndarray, config: ProjectConfig) -> np.ndarray:
    """Compute class means after imputation has filled the training chunk."""

    n_features = X.shape[1]                 # number of features in the current chunk
    means = np.empty((config.N_CLASSES, n_features), dtype=np.float64)  # class-by-feature means

    for class_id in range(config.N_CLASSES):  # estimate one class at a time
        X_class = X[y == class_id]          # rows belonging to the current class
        if X_class.shape[0] == 0:
            raise ValueError(f"Class {class_id} has no training rows.")
        means[class_id] = X_class.mean(axis=0, dtype=np.float64)  # mean after imputation

    return means.astype(config.PARAM_DTYPE)  # compact parameter vector for later scoring


def compute_filled_pooled_variance(
    X: np.ndarray,
    y: np.ndarray,
    means: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """
    Compute pooled within-class variance for the imputation-based method.

    Variance acts like a feature reliability weight. High within-class variance
    means the feature is noisy, so it receives less influence in the distance.
    """

    n_features = X.shape[1]                 # number of features in the current chunk
    pooled_sse = np.zeros(n_features, dtype=np.float64)  # sum of squared errors per feature

    for class_id in range(config.N_CLASSES):  # estimate one class at a time
        X_class = X[y == class_id].astype(np.float64, copy=False)
        mean_c = means[class_id].astype(np.float64, copy=False)  # class centroid for this chunk
        diff = X_class - mean_c             # within-class deviation from centroid
        pooled_sse += np.sum(diff * diff, axis=0)  # add class variance contribution

    denominator = max(X.shape[0] - config.N_CLASSES, 1)  # pooled variance degrees of freedom
    pooled_var = pooled_sse / denominator  # shared variance estimate for each feature
    pooled_var = np.nan_to_num(pooled_var, nan=1.0, posinf=1.0, neginf=1.0)  # finite safety fallback
    pooled_var = np.maximum(pooled_var, config.EPSILON)  # prevent zero variance

    return pooled_var.astype(config.PARAM_DTYPE)


def compute_observed_class_means_and_variance(
    X: np.ndarray,
    y: np.ndarray,
    config: ProjectConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate class means and pooled variance from observed values only.

    This is the imputation-free training step. NaNs are excluded from both means
    and variance. If a class-feature pair has no observed value, the global
    observed mean for that feature is used as a safe fallback.
    """

    n_features = X.shape[1]                 # number of features in the current chunk
    global_mean = safe_nanmean_by_column(X, config).astype(np.float64)  # fallback if class-feature has no data

    means = np.empty((config.N_CLASSES, n_features), dtype=np.float64)  # class-by-feature means
    class_has_observed_feature = np.zeros((config.N_CLASSES, n_features), dtype=bool)  # tracks observed class-feature pairs

    for class_id in range(config.N_CLASSES):  # estimate one class at a time
        X_class = X[y == class_id]          # rows belonging to the current class
        observed = ~np.isnan(X_class)       # observed mask for variance calculation
        counts = observed.sum(axis=0).astype(np.float64)  # observed count per feature
        sums = np.nansum(X_class, axis=0, dtype=np.float64)  # observed sum per feature

        means[class_id] = np.divide(
            sums,
            counts,
            out=global_mean.copy(),
            where=counts > 0,
        )
        class_has_observed_feature[class_id] = counts > 0  # valid mean source for this class-feature

    pooled_sse = np.zeros(n_features, dtype=np.float64)  # sum of squared errors per feature
    pooled_count = np.zeros(n_features, dtype=np.float64)  # observed values used in pooled variance

    for class_id in range(config.N_CLASSES):  # estimate one class at a time
        X_class = X[y == class_id].astype(np.float64, copy=False)
        observed = ~np.isnan(X_class)       # observed mask for variance calculation
        diff = np.where(observed, X_class - means[class_id], 0.0)  # ignore missing entries in SSE
        pooled_sse += np.sum(diff * diff, axis=0)  # add class variance contribution
        pooled_count += observed.sum(axis=0)  # increase observed degrees of freedom

    df_correction = class_has_observed_feature.sum(axis=0).astype(np.float64)  # class mean parameters estimated
    denominator = np.maximum(pooled_count - df_correction, 1.0)  # avoid zero denominator
    pooled_var = pooled_sse / denominator  # shared variance estimate for each feature
    pooled_var = np.nan_to_num(pooled_var, nan=1.0, posinf=1.0, neginf=1.0)  # finite safety fallback
    pooled_var = np.maximum(pooled_var, config.EPSILON)  # prevent zero variance

    return means.astype(config.PARAM_DTYPE), pooled_var.astype(config.PARAM_DTYPE)

# %%
################################################################################
# Gaussian Score Accumulation                                                  #
# Each feature chunk contributes one partial class-distance matrix.            #
# The final score matrix is the sum of chunk scores because Gaussian distance  #
# is additive over features.                                                   #
################################################################################

def accumulate_filled_gaussian_scores(
    score_matrix: np.ndarray,
    X_test_filled: np.ndarray,
    means: np.ndarray,
    pooled_var: np.ndarray,
    config: ProjectConfig,
) -> None:
    """
    Add one filled test chunk's Gaussian evidence to the score matrix.

    Full distance:
        D_c(x) = sum_j [(x_j - mu_cj)^2 / sigma_j^2]

    Expanded distance:
        sum_j x_j^2/sigma_j^2
        - 2 sum_j x_j*mu_cj/sigma_j^2
        + sum_j mu_cj^2/sigma_j^2

    The first term is independent of class for the same row, so omitting it does
    not change the argmin class decision.
    """

    inv_var = (1.0 / pooled_var).astype(config.PARAM_DTYPE)  # inverse variance weights reliable features more
    means_f32 = means.astype(config.PARAM_DTYPE, copy=False)  # compact class means for scoring
    weighted_means = means_f32 * inv_var    # mu/sigma^2 term in Gaussian distance
    centroid_terms = np.sum(means_f32 * means_f32 * inv_var, axis=1).astype(config.PARAM_DTYPE)  # class-only distance term

    for start in range(0, X_test_filled.shape[0], config.PREDICT_BATCH_SIZE):  # score test rows in small batches
        end = min(start + config.PREDICT_BATCH_SIZE, X_test_filled.shape[0])  # batch end index
        batch = X_test_filled[start:end].astype(config.DTYPE, copy=False)  # filled test batch
        score_matrix[start:end] += -2.0 * (batch @ weighted_means.T) + centroid_terms  # add filled Gaussian evidence


def accumulate_observed_gaussian_scores(
    score_matrix: np.ndarray,
    X_test: np.ndarray,
    means: np.ndarray,
    pooled_var: np.ndarray,
    config: ProjectConfig,
) -> None:
    """
    Add one observed-only test chunk's Gaussian evidence to the score matrix.

    Missing coordinates do not contribute. NaNs are changed to zero only for the
    matrix multiplication term. This is not imputation, because the observed mask
    prevents missing coordinates from contributing class terms.
    """

    inv_var = (1.0 / pooled_var).astype(config.PARAM_DTYPE)  # inverse variance weights reliable features more
    means_f32 = means.astype(config.PARAM_DTYPE, copy=False)  # compact class means for scoring
    weighted_means = means_f32 * inv_var    # mu/sigma^2 term in Gaussian distance
    class_feature_terms = means_f32 * means_f32 * inv_var  # class term used only where test values exist

    for start in range(0, X_test.shape[0], config.PREDICT_BATCH_SIZE):  # score test rows in small batches
        end = min(start + config.PREDICT_BATCH_SIZE, X_test.shape[0])
        batch = X_test[start:end]           # observed-feature test batch with NaNs preserved

        observed_mask = (~np.isnan(batch)).astype(config.PARAM_DTYPE)  # 1 for observed, 0 for missing
        batch_zero = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0).astype(  # zero only for multiplication
            config.DTYPE,
            copy=False,
        )

        score_matrix[start:end] += (
            -2.0 * (batch_zero @ weighted_means.T)
            + observed_mask @ class_feature_terms.T  # add class term only for observed coordinates
        )

# %%
################################################################################
# Partial Score Tasks                                                          #
# Each task loads one training chunk and one testing chunk, estimates Gaussian #
# parameters, computes scores, and releases memory.                            #
################################################################################

def compute_imputation_based_partial_scores(
    spec: ChunkSpec,
    y_train: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """
    Compute one chunk's partial scores for the imputation-based method.

    This function is used by both manual execution and Dask-delayed execution.
    That is important: the statistical method is not duplicated or changed. Only
    the executor changes.
    """

    train_path = config.TRAIN_DIR / spec.filename  # matching training chunk for this feature range
    test_path = config.TEST_DIR / spec.filename    # matching testing chunk for this feature range

    local_scores = np.zeros((config.TEST_ROWS, config.N_CLASSES), dtype=config.SCORE_DTYPE)  # partial scores from one chunk

    X_train = read_feature_chunk(train_path, config.TRAIN_ROWS, config)  # load current training chunk only
    column_means = safe_nanmean_by_column(X_train, config)  # training means for leakage-safe filling
    X_train_filled = fill_nan_with_column_means(X_train, column_means, config)  # completed training chunk

    del X_train
    gc.collect()

    means = compute_filled_class_means(X_train_filled, y_train, config)  # class centroids after filling
    pooled_var = compute_filled_pooled_variance(X_train_filled, y_train, means, config)  # shared variances after filling

    del X_train_filled
    gc.collect()

    X_test = read_feature_chunk(test_path, config.TEST_ROWS, config)  # load current testing chunk only
    X_test_filled = fill_nan_with_column_means(X_test, column_means, config)  # use train means to fill test NaNs

    del X_test, column_means
    gc.collect()

    accumulate_filled_gaussian_scores(local_scores, X_test_filled, means, pooled_var, config)  # add filled chunk scores

    del X_test_filled, means, pooled_var
    gc.collect()

    return local_scores                     # return one chunk contribution to total score


def compute_imputation_free_partial_scores(
    spec: ChunkSpec,
    y_train: np.ndarray,
    config: ProjectConfig,
) -> np.ndarray:
    """
    Compute one chunk's partial scores for the imputation-free method.

    NaNs are not filled. The chunk contributes evidence only from observed
    coordinates.
    """

    train_path = config.TRAIN_DIR / spec.filename  # matching training chunk for this feature range
    test_path = config.TEST_DIR / spec.filename    # matching testing chunk for this feature range

    local_scores = np.zeros((config.TEST_ROWS, config.N_CLASSES), dtype=config.SCORE_DTYPE)  # partial scores from one chunk

    X_train = read_feature_chunk(train_path, config.TRAIN_ROWS, config)  # load current training chunk only
    means, pooled_var = compute_observed_class_means_and_variance(X_train, y_train, config)  # observed-only parameters

    del X_train
    gc.collect()

    X_test = read_feature_chunk(test_path, config.TEST_ROWS, config)  # load current testing chunk only
    accumulate_observed_gaussian_scores(local_scores, X_test, means, pooled_var, config)  # add observed-only scores

    del X_test, means, pooled_var
    gc.collect()

    return local_scores

# %%
################################################################################
# Adaptive Architecture Selection and Runners                                  #
# The program uses controlled Dask-delayed execution when available and        #
# memory-safe, otherwise it uses manual sequential chunking.                   #
################################################################################

TaskFunction = Callable[[ChunkSpec, np.ndarray, ProjectConfig], np.ndarray]  # scoring function signature


def choose_architecture(config: ProjectConfig) -> Tuple[str, str]:
    """Choose Dask-delayed primary architecture or manual fallback."""

    if not config.USE_DASK_IF_AVAILABLE:
        return "manual", "Manual chunking selected by configuration."

    if dask is None or delayed is None:
        return (
            "manual",
            "Dask is not installed, so the program is using manual chunking fallback.",
        )

    if not validate_dask_parallelism(config):
        return (
            "manual",
            "Dask parallelism would exceed the active-feature rule, so the program is using manual chunking fallback.",
        )

    return (
        "dask",
        "Dask-delayed controlled task graph selected as the primary architecture.",
    )


def run_manual_score_accumulation(
    task_function: TaskFunction,
    y_train: np.ndarray,
    chunk_specs: List[ChunkSpec],
    config: ProjectConfig,
) -> Tuple[np.ndarray, float]:
    """Run one method with manual sequential chunking."""

    start_time = time.perf_counter()        # start runtime timer for this method
    total_scores = np.zeros((config.TEST_ROWS, config.N_CLASSES), dtype=config.SCORE_DTYPE)  # accumulated scores for all chunks

    for spec in chunk_specs:                # manual path processes one chunk at a time
        partial_scores = task_function(spec, y_train, config)  # score the current chunk
        total_scores += partial_scores      # add current chunk evidence
        del partial_scores
        gc.collect()

    runtime = time.perf_counter() - start_time  # elapsed time for this method
    return total_scores, runtime


def run_dask_score_accumulation(
    task_function: TaskFunction,
    y_train: np.ndarray,
    chunk_specs: List[ChunkSpec],
    config: ProjectConfig,
) -> Tuple[np.ndarray, float]:
    """Run one method with controlled Dask-delayed chunk tasks."""

    if dask is None or delayed is None:
        raise RuntimeError("Dask is not available.")

    start_time = time.perf_counter()        # start runtime timer for this method
    total_scores = np.zeros((config.TEST_ROWS, config.N_CLASSES), dtype=config.SCORE_DTYPE)  # accumulated scores for all chunks

    groups = list(chunk_groups(chunk_specs, config.MAX_PARALLEL_CHUNKS))  # controlled Dask batches

    for group in groups:                    # each group respects active-feature limit
        tasks = [                           # delayed tasks for this chunk group
            delayed(task_function, pure=False)(spec, y_train, config)  # one delayed chunk score
            for spec in group
        ]

        partial_results = dask.compute(     # execute only this small group
            *tasks,
            scheduler="threads",
            num_workers=len(group),          # worker count equals safe group size
        )

        for partial_scores in partial_results:  # combine completed chunk scores
            total_scores += partial_scores      # add current chunk evidence

        del partial_results, tasks
        gc.collect()

    runtime = time.perf_counter() - start_time  # elapsed time for this method
    return total_scores, runtime


def run_method_with_selected_architecture(
    task_function: TaskFunction,
    architecture: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    chunk_specs: List[ChunkSpec],
    config: ProjectConfig,
) -> Tuple[float, float]:
    """Run one method, predict classes, and return accuracy/runtime."""

    if architecture == "dask":              # use preferred Dask path when safe
        scores, runtime = run_dask_score_accumulation(task_function, y_train, chunk_specs, config)
    elif architecture == "manual":          # fallback path when Dask is unavailable or unsafe
        scores, runtime = run_manual_score_accumulation(task_function, y_train, chunk_specs, config)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    predictions = np.argmin(scores, axis=1).astype(np.int64)  # smallest Gaussian distance wins
    accuracy = compute_accuracy(y_test, predictions)  # final validation accuracy

    del scores, predictions
    gc.collect()

    return accuracy, runtime


# %%
################################################################################
# Required Printed Output                                                      #
# This section controls exactly what the grader sees in the terminal.          #
# It prints the required accuracy, runtime, method justification, and          #
# conclusion paragraphs in the assignment-required structure.                  #
################################################################################

import textwrap                            # wraps long required paragraphs for terminal readability

OUTPUT_WIDTH = 88                         # paragraph width that fits common notebook screens


def print_rule() -> None:
    """Print a consistent section divider."""

    print("=" * 70)                       # visual divider for required output sections


def print_wrapped(text: str) -> None:
    """Print long paragraph text in readable terminal-width lines."""

    print(
        textwrap.fill(
            text,
            width=OUTPUT_WIDTH,            # keep printed paragraphs screen-friendly
            break_long_words=False,
            break_on_hyphens=False,
        )
    )


def active_feature_sentence(architecture: str, config: ProjectConfig) -> str:
    """Describe the active-feature memory proof without changing the algorithm."""

    if architecture == "dask":              # use preferred Dask path when safe
        active_features = config.MAX_PARALLEL_CHUNKS * config.CHUNK_SIZE  # Dask active feature count
        return (
            f"The method is memory-safe because the controlled Dask path activates "
            f"at most {config.MAX_PARALLEL_CHUNKS} chunks at once, so "
            f"{config.MAX_PARALLEL_CHUNKS} * {config.CHUNK_SIZE} = {active_features} "
            f"active features, which is below the allowed {max_allowed_active_features(config)}."
        )

    return (
        f"The method is memory-safe because manual chunking activates one "
        f"{config.CHUNK_SIZE}-feature chunk at a time, which is below the allowed "
        f"{max_allowed_active_features(config)}."
    )


def print_header(architecture: str, architecture_reason: str, config: ProjectConfig) -> None:
    """Keep the starting output compact so required values remain visible."""

    print_rule()
    print("Final Project: Adaptive Controlled Chunked Gaussian Classifier")
    print_rule()
    print(f"Architecture selected: {architecture}")
    print(
        f"Memory proof: {config.MAX_PARALLEL_CHUNKS if architecture == 'dask' else 1} "
        f"* {config.CHUNK_SIZE} <= {max_allowed_active_features(config)} active features"
    )


def print_imputation_based_results(accuracy: float, runtime: float, architecture: str) -> None:
    # Required paragraph 1:
    # This printed comment explains why the selected imputation-based method is
    # appropriate and also explains the weakness of mean imputation.
    print("\n" + "=" * 70)
    print("Imputation-Based Method: Training-Mean-Imputed Diagonal Gaussian Classifier")
    print_rule()
    print(f"Imputation-Based Accuracy: {accuracy:.6f}")  # required accuracy output
    print(f"Imputation-Based Runtime: {runtime:.2f} seconds")  # required runtime output
    print("Imputation-Based Justification:", end=" ")
    print_wrapped(
        "This method replaces each missing value with the corresponding training-column "
        "mean, then trains a diagonal Gaussian discriminant classifier on each 1,000-feature "
        "chunk. Mean imputation was selected as a defensible low-cost baseline because the "
        "project states that missingness is MCAR, so the observed training-column mean can "
        "estimate the feature center without using test labels. Constant-zero imputation was "
        "not selected because these features are continuous Gaussian-like measurements and "
        "zero is not generally the center of each feature. The main limitation is that mean "
        "imputation inserts estimates rather than true measurements, which can reduce variance "
        "and blur class separation; therefore it is expected to be less accurate than a method "
        "that uses only truly observed coordinates."
    )


def print_imputation_free_results(accuracy: float, runtime: float, architecture: str, config: ProjectConfig) -> None:
    # Required paragraph 2:
    # This printed comment explains how the method works without imputation.
    # Since the project states the missing data are MCAR, observed-feature
    # scoring is reasonable because missing positions are not systematically
    # tied to class labels.
    print("\n" + "=" * 70)
    print("Imputation-Free Method: Observed-Feature Diagonal Gaussian Classifier")
    print_rule()
    print(f"Imputation-Free Accuracy: {accuracy:.6f}")  # required accuracy output
    print(f"Imputation-Free Runtime: {runtime:.2f} seconds")  # required runtime output
    print("Imputation-Free Justification:", end=" ")
    print_wrapped(
        "This method does not replace NaNs. It estimates class means and pooled feature "
        "variances from observed training values only, then scores each test row only over "
        "the coordinates that are actually observed. Mathematically, this implements the "
        "class-dependent part of a diagonal Gaussian discriminant distance under shared "
        "pooled variance. This matches the Gaussian-like prototype structure of the generated "
        "data while avoiding artificial fill values. Because the missingness is MCAR, using "
        "observed values without imputation is reasonable because the missing positions are "
        "not systematically tied to class labels. Missing coordinates contribute nothing to "
        "the score, so the method uses all real available evidence in each row. "
        + active_feature_sentence(architecture, config)
    )


def print_conclusion(
    # Required paragraph 3:
    # This function prints both final accuracies, both runtimes, and a conclusion
    # explaining which method performed better and why the memory-safe chunked
    # architecture satisfies the project constraint.
    imputation_based_accuracy: float,
    imputation_based_runtime: float,
    imputation_free_accuracy: float,
    imputation_free_runtime: float,
    architecture: str,
    config: ProjectConfig,
) -> None:
    print("\n" + "=" * 70)
    print("Conclusion:")
    print_rule()
    print(f"Imputation-Based Accuracy: {imputation_based_accuracy:.6f}")  # repeat required accuracy
    print(f"Imputation-Based Runtime: {imputation_based_runtime:.2f} seconds")  # repeat required runtime
    print(f"Imputation-Free Accuracy: {imputation_free_accuracy:.6f}")  # repeat required accuracy
    print(f"Imputation-Free Runtime: {imputation_free_runtime:.2f} seconds")  # repeat required runtime

    if imputation_free_accuracy > imputation_based_accuracy:
        winner = "the imputation-free method"  # selected when observed-feature accuracy is higher
    elif imputation_based_accuracy > imputation_free_accuracy:
        winner = "the imputation-based method"  # selected when filled-data accuracy is higher
    else:
        winner = "both methods with equal accuracy"  # tie case

    print("Conclusion:", end=" ")
    print_wrapped(
        "The stronger predictive method is "
        + winner
        + ". This decision is based mainly on validation accuracy, while runtime is "
        "reported as the computational cost of each approach. The imputation-based "
        "classifier is simple and efficient, but it changes the data distribution by "
        "inserting mean values for many missing feature entries. The imputation-free "
        "classifier is more faithful to the missing-data structure because it evaluates "
        "the Gaussian class distance only on observed coordinates. Since the data are "
        "MCAR and generated from class-specific Gaussian-like prototypes, the imputation-free "
        "approach is expected to preserve more class information for this dataset. From a "
        "systems engineering perspective, both methods satisfy the same memory and runtime "
        "constraints, but the imputation-free method uses the available observed evidence "
        "more effectively. From a Six Sigma view, the improvement is the shift from repairing "
        "the data with many average values to controlling the classification process around "
        "the actual observed measurements. Both methods process vertical feature chunks and "
        "never materialize the full 10,000-feature matrix."
    )


# %%
################################################################################
# Main Project Pipeline                                                        #
# The main function validates files, selects the architecture, loads labels,   #
# runs both required methods, prints results, and releases memory.             #
# This is the only function called at the end of the notebook/script.          #
################################################################################

def main(config: ProjectConfig = CONFIG) -> None:
    """Run the complete final project deliverable."""

    print("\n" + "=" * 70)
    print("START CODE FOR", NAME, "ASU ID:", ASU_ID)  # required start line

    chunk_specs = make_chunk_specs(config)  # create metadata for all 10 feature chunks
    validate_environment(config, chunk_specs)  # check folders, files, metadata, and memory rule

    architecture, architecture_reason = choose_architecture(config)  # choose Dask or manual fallback
    print_header(architecture, architecture_reason, config)  # print compact architecture proof

    y_train = read_labels(config.TRAIN_LABEL_PATH, config.TRAIN_ROWS, config)  # labels for training statistics
    y_test = read_labels(config.TEST_LABEL_PATH, config.TEST_ROWS, config)  # labels used only for final accuracy
    validate_training_class_coverage(y_train, config)  # confirm all 100 classes exist in training data

    imputation_based_accuracy, imputation_based_runtime = run_method_with_selected_architecture(  # run filled-data method
        task_function=compute_imputation_based_partial_scores,
        architecture=architecture,
        y_train=y_train,
        y_test=y_test,
        chunk_specs=chunk_specs,
        config=config,
    )
    print_imputation_based_results(imputation_based_accuracy, imputation_based_runtime, architecture)  # print required method 1 results

    imputation_free_accuracy, imputation_free_runtime = run_method_with_selected_architecture(  # run observed-feature method
        task_function=compute_imputation_free_partial_scores,
        architecture=architecture,
        y_train=y_train,
        y_test=y_test,
        chunk_specs=chunk_specs,
        config=config,
    )
    print_imputation_free_results(imputation_free_accuracy, imputation_free_runtime, architecture, config)  # print required method 2 results

    print_conclusion(                       # print required final comparison paragraph
        imputation_based_accuracy=imputation_based_accuracy,
        imputation_based_runtime=imputation_based_runtime,
        imputation_free_accuracy=imputation_free_accuracy,
        imputation_free_runtime=imputation_free_runtime,
        architecture=architecture,
        config=config,
    )

    del y_train, y_test                     # release label arrays after final output
    gc.collect()

    print("\nEND CODE FOR", NAME, "ASU ID:", ASU_ID)  # required end line
    print("=" * 70)                       # visual divider for required output sections


# %%
################################################################################
# Final Execution                                                              #
# This standard Python entry point runs the full validated project pipeline.   #
################################################################################

if __name__ == "__main__":
    main()
