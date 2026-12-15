#!/usr/bin/env python3

"""

Note that this is incomplete and AI was used to assist with code creation - needs reviewing and cleanup.

Collinearity analysis for Random Forest features.

Background:
Following Rousseau et al. (2022), predictor variables are evaluated for
collinearity to identify redundancy.

Random Forests do not require predictors to be uncorrelated. However,
highly correlated predictors can make the relative importance of
individual variables difficult to interpret (Breiman, 2001).

Three statistical methods are used:

1. Partial correlation:
   Measures the relationship between two variables while controlling
   for the effects of other variables.

2. Collinearity analysis in a linear model:
   Evaluates whether predictors have redundant linear relationships
   with one another.

3. Variance Inflation Factor (VIF):
   Measures how much a predictor can be explained by the other
   predictors in the feature set. Higher VIF indicates greater
   multicollinearity.

Purpose:
Identify redundant predictors and assess whether correlated features
make individual RF feature importance difficult to interpret.

The analysis is conducted separately for Set A and Set B.

Set A:
The main analysis, since these features are used for the RF and CNN
comparison.

Set B:
Evaluates whether adding temporal and background features introduces
additional collinearity.

Outputs for both sets A and B:
- rf_feature_correlations.csv
- rf_feature_partial_correlations.csv
- rf_feature_vif.csv

Feature selection:
The initial RF runs retain all planned features. A separate reduced-
feature experiment will evaluate the effect of removing redundant
predictors.

Run this code using python /analyze_features.rf

"""

# Analyze set A and B seperately


from paths import path
import pandas as pd
from pathlib import Path
import numpy as np

rf_features_file = path("processed") / "rf_features_raw.csv"

# --------------------------------------------------
# Configuration
# --------------------------------------------------

output_dir = Path(rf_features_file).parent / "rf_feature_analysis"

CORRELATION_THRESHOLD = 0.80
VIF_THRESHOLD = 5.0

# Set A: Main RF feature set
SET_A = [
    "mean_sv_67",
    "mean_sv_125",
    "diff_125_67",
    "sd_sv_67",
    "sd_sv_125",
    "skew_sv_67",
    "skew_sv_125",
    "kurt_sv_67",
    "kurt_sv_125",
    "max_sv_67",
    "max_sv_125",
    "cv_sv_67",
    "mean_depth_m",
    "depth_below_surface_m",
    "height_m",
    "length_min",
    "area_m_min",
]

# Set B: Set A plus temporal and background features
SET_B = SET_A + [
    "hour",
    "day_of_year",
    "solar_elevation",
    "background_sv_67",
]

# --------------------------------------------------
# Data preparation
# --------------------------------------------------

def load_features():
    """Load the RF feature table."""

    df = pd.read_csv(rf_features_file)

    print(f"Loaded {len(df)} regions.")
    print(f"Available columns: {len(df.columns)}")

    return df


def prepare_feature_set(df, features, set_name):
    """
    Select numeric predictor columns and remove incomplete rows.

    Metadata and classification labels are excluded because they
    are not predictors in the feature sets.
    """

    missing = [col for col in features if col not in df.columns]

    if missing:
        raise ValueError(
            f"{set_name} is missing required features: {missing}"
        )

    X = df[features].copy()

    # Convert feature columns to numeric values.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Remove columns with no variation.
    constant_columns = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]

    if constant_columns:
        print(
            f"\n{set_name}: Removing constant columns: "
            f"{constant_columns}"
        )
        X = X.drop(columns=constant_columns)

    # Use the same complete observations for all analyses.
    before = len(X)
    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(X)

    print(f"\n{set_name}")
    print(f"Features: {len(X.columns)}")
    print(f"Complete regions: {len(X)}")
    print(f"Regions excluded due to missing values: {dropped}")

    if len(X) <= len(X.columns) + 1:
        raise ValueError(
            f"{set_name} has too few complete observations "
            "for the number of predictors."
        )

    return X


# --------------------------------------------------
# 1. Pearson correlation
# --------------------------------------------------

def calculate_pearson(X, output_prefix):
    """
    Calculate pairwise Pearson correlations.

    A high absolute correlation indicates that two predictors
    have a strong linear relationship.
    """

    corr = X.corr(method="pearson")

    corr.to_csv(
        output_dir / f"{output_prefix}_pearson_matrix.csv"
    )

    # Convert the matrix into a list of unique feature pairs.
    pairs = []

    columns = corr.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            r = corr.iloc[i, j]

            pairs.append({
                "feature_1": columns[i],
                "feature_2": columns[j],
                "pearson_r": r,
                "absolute_r": abs(r),
                "high_correlation": (
                    abs(r) >= CORRELATION_THRESHOLD
                ),
            })

    results = pd.DataFrame(pairs)

    results = results.sort_values(
        "absolute_r",
        ascending=False
    )

    results.to_csv(
        output_dir / f"{output_prefix}_pearson_pairs.csv",
        index=False
    )

    print("\nHighest Pearson correlations:")
    print(results.head(10).to_string(index=False))

    return corr, results


# --------------------------------------------------
# 2. Partial correlation
# --------------------------------------------------

def calculate_partial_correlation(X, output_prefix):
    """
    Calculate partial correlations between all feature pairs.

    For each pair, both variables are regressed against all
    remaining predictors. The correlation between the resulting
    residuals is the partial correlation.

    This controls for the linear effects of the other predictors.
    """

    columns = X.columns.tolist()
    n_features = len(columns)

    partial = pd.DataFrame(
        np.nan,
        index=columns,
        columns=columns
    )

    for i in range(len(partial.columns)):
        partial.iat[i, i] = 1.0

    # Standardize predictors before residualization.
    Z = (X - X.mean()) / X.std(ddof=0)

    for i in range(n_features):

        for j in range(i + 1, n_features):

            x_name = columns[i]
            y_name = columns[j]

            # All predictors except the pair being tested.
            control_names = [
                name for k, name in enumerate(columns)
                if k != i and k != j
            ]

            x = Z[x_name].to_numpy()
            y = Z[y_name].to_numpy()

            if control_names:
                controls = Z[control_names].to_numpy()

                # Include an intercept in the control regression.
                controls = np.column_stack([
                    np.ones(len(controls)),
                    controls
                ])

                # Remove the effects of the control variables.
                x_residual = x - controls @ np.linalg.lstsq(
                    controls, x, rcond=None
                )[0]

                y_residual = y - controls @ np.linalg.lstsq(
                    controls, y, rcond=None
                )[0]

            else:
                x_residual = x
                y_residual = y

            # If either residual has no variation, the partial
            # correlation cannot be calculated reliably.
            if (
                np.std(x_residual) < 1e-12
                or np.std(y_residual) < 1e-12
            ):
                r = np.nan
            else:
                r = np.corrcoef(
                    x_residual,
                    y_residual
                )[0, 1]

            partial.iloc[i, j] = r
            partial.iloc[j, i] = r

    partial.to_csv(
        output_dir / f"{output_prefix}_partial_matrix.csv"
    )

    pairs = []

    for i in range(n_features):
        for j in range(i + 1, n_features):

            r = partial.iloc[i, j]

            pairs.append({
                "feature_1": columns[i],
                "feature_2": columns[j],
                "partial_r": r,
                "absolute_r": abs(r) if pd.notna(r) else np.nan,
                "high_partial_correlation": (
                    abs(r) >= CORRELATION_THRESHOLD
                    if pd.notna(r) else False
                ),
            })

    results = pd.DataFrame(pairs)

    results = results.sort_values(
        "absolute_r",
        ascending=False
    )

    results.to_csv(
        output_dir / f"{output_prefix}_partial_pairs.csv",
        index=False
    )

    print("\nHighest partial correlations:")
    print(results.head(10).to_string(index=False))

    return partial, results


# --------------------------------------------------
# 3. Linear-model collinearity analysis
# --------------------------------------------------

def calculate_linear_collinearity(X, output_prefix):
    """
    Calculate condition indices and variance-decomposition
    proportions using the standardized predictor matrix.

    Condition indices indicate near-linear dependencies among
    predictors.

    Variance-decomposition proportions help identify which
    predictors contribute to those dependencies.
    """

    columns = X.columns.tolist()

    # Standardize all predictors.
    Z = (X - X.mean()) / X.std(ddof=0)

    # Correlation matrix of standardized predictors.
    correlation_matrix = np.corrcoef(
        Z.to_numpy(),
        rowvar=False
    )

    # Eigenvalue decomposition.
    eigenvalues, eigenvectors = np.linalg.eigh(
        correlation_matrix
    )

    # Sort eigenvalues from largest to smallest.
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Avoid division by zero for singular matrices.
    safe_eigenvalues = np.maximum(eigenvalues, 1e-15)

    condition_indices = np.sqrt(
        eigenvalues[0] / safe_eigenvalues
    )

    # Variance-decomposition proportions.
    variance_components = (
        eigenvectors ** 2
    ) / safe_eigenvalues[np.newaxis, :]

    variance_proportions = (
        variance_components /
        variance_components.sum(axis=1, keepdims=True)
    )

    # Condition index results.
    condition_results = pd.DataFrame({
        "dimension": np.arange(1, len(eigenvalues) + 1),
        "eigenvalue": eigenvalues,
        "condition_index": condition_indices,
    })

    condition_results.to_csv(
        output_dir / f"{output_prefix}_condition_indices.csv",
        index=False
    )

    # Variance-decomposition proportions.
    variance_results = pd.DataFrame(
        variance_proportions,
        index=columns,
        columns=[
            f"dimension_{i}"
            for i in range(1, len(eigenvalues) + 1)
        ]
    )

    variance_results.to_csv(
        output_dir / f"{output_prefix}_variance_proportions.csv"
    )

    # Long-format version for easier interpretation.
    long_results = []

    for feature in columns:
        for dimension in range(len(eigenvalues)):

            long_results.append({
                "feature": feature,
                "dimension": dimension + 1,
                "eigenvalue": eigenvalues[dimension],
                "condition_index": condition_indices[dimension],
                "variance_proportion": (
                    variance_proportions[
                        columns.index(feature), dimension
                    ]
                ),
            })

    long_results = pd.DataFrame(long_results)

    long_results.to_csv(
        output_dir / f"{output_prefix}_linear_collinearity.csv",
        index=False
    )

    print("\nCondition indices:")
    print(condition_results.to_string(index=False))

    return condition_results, variance_results


# --------------------------------------------------
# 4. Variance Inflation Factor (VIF)
# --------------------------------------------------

def calculate_vif(X, output_prefix):
    """
    Calculate VIF for each predictor.

    Each predictor is regressed against all remaining predictors.

    VIF = 1 / (1 - R-squared)

    A higher VIF indicates that a predictor is more strongly
    explained by the remaining predictors.
    """

    columns = X.columns.tolist()

    # Standardization improves numerical stability.
    Z = (X - X.mean()) / X.std(ddof=0)

    vif_results = []

    for feature in columns:

        y = Z[feature].to_numpy()

        other_features = [
            col for col in columns
            if col != feature
        ]

        if other_features:
            X_other = Z[other_features].to_numpy()

            # Include intercept.
            X_other = np.column_stack([
                np.ones(len(X_other)),
                X_other
            ])

            coefficients = np.linalg.lstsq(
                X_other,
                y,
                rcond=None
            )[0]

            predicted = X_other @ coefficients

            residual_sum_squares = np.sum(
                (y - predicted) ** 2
            )

            total_sum_squares = np.sum(
                (y - y.mean()) ** 2
            )

            r_squared = (
                1 - residual_sum_squares / total_sum_squares
            )

            r_squared = np.clip(r_squared, 0, 1)

            if r_squared >= 1 - 1e-12:
                vif = np.inf
            else:
                vif = 1 / (1 - r_squared)

        else:
            r_squared = 0.0
            vif = 1.0

        vif_results.append({
            "feature": feature,
            "r_squared": r_squared,
            "vif": vif,
            "high_vif": vif >= VIF_THRESHOLD,
        })

    results = pd.DataFrame(vif_results)

    results = results.sort_values(
        "vif",
        ascending=False
    )

    results.to_csv(
        output_dir / f"{output_prefix}_vif.csv",
        index=False
    )

    print("\nVIF results:")
    print(results.to_string(index=False))

    return results


# --------------------------------------------------
# Run analysis
# --------------------------------------------------

def analyze_feature_set(df, features, set_name, output_prefix):

    print("\n" + "=" * 60)
    print(f"ANALYZING {set_name}")
    print("=" * 60)

    X = prepare_feature_set(
        df,
        features,
        set_name
    )

    # 1. Pearson correlation
    calculate_pearson(
        X,
        output_prefix
    )

    # 2. Partial correlation
    calculate_partial_correlation(
        X,
        output_prefix
    )

    # 3. Linear-model collinearity
    calculate_linear_collinearity(
        X,
        output_prefix
    )

    # 4. VIF
    calculate_vif(
        X,
        output_prefix
    )


def main():

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_features()

    analyze_feature_set(
        df,
        SET_A,
        "Set A",
        "set_a"
    )

    analyze_feature_set(
        df,
        SET_B,
        "Set B",
        "set_b"
    )

    print("\nAnalysis complete.")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()



