"""
Alternating Least Squares (ALS) for implicit feedback.
Logs params, metrics and artifacts to MLflow.
"""

import pickle

import mlflow
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.load_data import load_ratings


def _to_numpy(matrix):
    """Convert implicit GPU/CPU factor matrices to NumPy arrays."""
    if hasattr(matrix, "to_numpy"):  # GPU Matrix
        return matrix.to_numpy()
    return np.array(matrix, dtype=np.float64)


def train_als(
    factors: int = 50,
    regularization: float = 0.1,
    iterations: int = 15,
    random_state: int = 42,
):
    """Train ALS model with implicit library and log to MLflow."""
    from implicit.als import AlternatingLeastSquares

    ratings = load_ratings()

    # Build user-item matrix
    user_item = ratings.pivot(
        index="user_id", columns="item_id", values="rating"
    ).fillna(0)

    # Train/test split
    train_users, test_users = train_test_split(
        user_item.index, test_size=0.2, random_state=random_state
    )
    train_matrix = user_item.loc[train_users]
    test_matrix = user_item.loc[test_users]

    # Convert to CSR matrix for implicit (rows = users)
    train_csr = csr_matrix(train_matrix.values)

    # Train ALS (implicit expects item-user, so transpose)
    als = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=random_state,
    )
    als.fit(train_csr.T)  # implicit expects items x users

    # Convert GPU/CPU matrices to NumPy arrays
    user_factors = _to_numpy(als.user_factors)
    item_factors = _to_numpy(als.item_factors)

    # Ensure correct orientation (user_factors rows = train_matrix rows)
    if user_factors.shape[0] != len(train_matrix.index):
        user_factors, item_factors = item_factors, user_factors

    # Build prediction matrix manually (only for train users to compute RMSE)
    preds = user_factors @ item_factors.T
    preds_df = pd.DataFrame(
        preds, index=train_matrix.index, columns=train_matrix.columns
    )

    common_items = test_matrix.columns.intersection(preds_df.columns)
    y_true = test_matrix[common_items].values.flatten()
    y_pred = preds_df.reindex(test_matrix.index)[common_items].values.flatten()
    y_pred = np.nan_to_num(y_pred, nan=0.0)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Save model factors and mappings
    model_data = {
        "user_factors": user_factors,
        "item_factors": item_factors,
    }
    with open("als_model.pkl", "wb") as f:
        pickle.dump(model_data, f)

    # Save user/item mappings for API use
    user_mapping = {u: i for i, u in enumerate(train_matrix.index)}
    item_mapping = {i: j for j, i in enumerate(train_matrix.columns)}

    with open("als_user_mapping.pkl", "wb") as f:
        pickle.dump(user_mapping, f)
    with open("als_item_mapping.pkl", "wb") as f:
        pickle.dump(item_mapping, f)

    # Save a residual histogram
    import matplotlib.pyplot as plt

    plt.hist(y_true - y_pred, bins=50)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.title("ALS residual histogram")
    plot_path = "als_residuals.png"
    plt.savefig(plot_path)
    plt.close()

    # Log everything to MLflow
    with mlflow.start_run():
        mlflow.log_param("model", "ALS")
        mlflow.log_param("factors", factors)
        mlflow.log_param("regularization", regularization)
        mlflow.log_param("iterations", iterations)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_artifact("als_model.pkl")
        mlflow.log_artifact("als_user_mapping.pkl")
        mlflow.log_artifact("als_item_mapping.pkl")
        mlflow.log_artifact(plot_path)

    print(f"ALS model trained. RMSE: {rmse:.4f}")
    return als


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ALS baseline model")
    parser.add_argument("--factors", type=int, default=50)
    parser.add_argument("--regularization", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    train_als(
        factors=args.factors,
        regularization=args.regularization,
        iterations=args.iterations,
        random_state=args.random_state,
    )
