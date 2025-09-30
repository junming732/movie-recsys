"""
Baseline Non-negative Matrix Factorization (NMF) model.
Logs params, metrics and artifacts to MLflow.
"""

import pickle

import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.load_data import load_ratings


def train_nmf(n_components: int = 50, random_state: int = 42):
    """Train NMF model and log with MLflow."""
    ratings = load_ratings()

    user_item = ratings.pivot(
        index="user_id", columns="item_id", values="rating"
    ).fillna(0)

    train_users, test_users = train_test_split(
        user_item.index, test_size=0.2, random_state=random_state
    )
    train_matrix = user_item.loc[train_users]
    test_matrix = user_item.loc[test_users]

    nmf = NMF(n_components=n_components, random_state=random_state)
    user_factors = nmf.fit_transform(train_matrix)
    item_factors = nmf.components_.T

    preds = user_factors @ item_factors.T
    preds_df = pd.DataFrame(
        preds, index=train_matrix.index, columns=train_matrix.columns
    )

    common_items = test_matrix.columns.intersection(preds_df.columns)
    y_true = test_matrix[common_items].values.flatten()
    y_pred = preds_df.reindex(test_matrix.index)[common_items].values.flatten()
    y_pred = np.nan_to_num(y_pred, nan=0.0)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Save model locally
    model_path = "nmf_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(nmf, f)

    # Save a simple histogram plot of residuals
    import matplotlib.pyplot as plt

    plt.hist(y_true - y_pred, bins=50)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.title("Residual histogram")
    plot_path = "residuals.png"
    plt.savefig(plot_path)
    plt.close()

    # Log to MLflow
    with mlflow.start_run():
        mlflow.log_param("model", "NMF")
        mlflow.log_param("n_components", n_components)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(plot_path)

    print(f"NMF model trained. RMSE: {rmse:.4f}")
    return nmf


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train NMF baseline model")
    parser.add_argument("--n_components", type=int, default=50)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    train_nmf(n_components=args.n_components, random_state=args.random_state)
