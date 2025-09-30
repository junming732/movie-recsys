"""
Baseline Matrix Factorization using scikit-learn's TruncatedSVD.
No dependency on scikit-surprise, works with numpy>=2.
"""

import pickle

import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.load_data import load_ratings


def train_baseline(n_components: int = 50, random_state: int = 42):
    """Train baseline MF model using TruncatedSVD and log with MLflow."""
    ratings = load_ratings()

    # Build user-item matrix
    user_item = ratings.pivot(
        index="user_id", columns="item_id", values="rating"
    ).fillna(0)

    # Train/test split at user level
    train_users, test_users = train_test_split(
        user_item.index, test_size=0.2, random_state=random_state
    )
    train_matrix = user_item.loc[train_users]
    test_matrix = user_item.loc[test_users]

    # Train SVD
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    user_factors = svd.fit_transform(train_matrix)
    item_factors = svd.components_.T

    # Reconstruct ratings
    preds = user_factors @ item_factors.T
    preds_df = pd.DataFrame(
        preds, index=train_matrix.index, columns=train_matrix.columns
    )

    # Evaluate on test set
    common_items = test_matrix.columns.intersection(preds_df.columns)
    y_true = test_matrix[common_items].values.flatten()
    y_pred = preds_df.reindex(test_matrix.index)[common_items].values.flatten()

    # Replace NaNs with 0 for safety
    y_pred = np.nan_to_num(y_pred, nan=0.0)

    # Compute RMSE manually (robust across sklearn versions)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Save model
    with open("svd_model.pkl", "wb") as f:
        pickle.dump(svd, f)

    with mlflow.start_run():
        mlflow.log_param("n_components", n_components)
        mlflow.log_metric("rmse", rmse)

    print(f"Baseline MF trained (TruncatedSVD). RMSE: {rmse:.4f}")
    return svd


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train baseline MF model")
    parser.add_argument(
        "--n_components",
        type=int,
        default=50,
        help="Number of latent components for TruncatedSVD",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for train/test split and SVD",
    )
    args = parser.parse_args()

    train_baseline(n_components=args.n_components, random_state=args.random_state)
