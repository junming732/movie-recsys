"""
FastAPI service for Movie Recommender System.
Serves both SVD (TruncatedSVD) and ALS (implicit feedback) models.
"""

import os
import pickle

import numpy as np
import pandas as pd
from fastapi import FastAPI

from src.data.load_data import load_movies, load_ratings

app = FastAPI()

# -----------------------------------------------------------
# Load SVD model (TruncatedSVD baseline)
# -----------------------------------------------------------
if not os.path.exists("svd_model.pkl"):
    raise RuntimeError(
        "SVD model file not found. Please run `python -m src.models.baseline_mf` first."
    )

with open("svd_model.pkl", "rb") as f:
    svd = pickle.load(f)

ratings = load_ratings()
movies = load_movies()

# Build full user-item matrix (needed for SVD recommendations)
user_item = ratings.pivot(index="user_id", columns="item_id", values="rating").fillna(0)

# -----------------------------------------------------------
# Load ALS model (implicit feedback)
# -----------------------------------------------------------
if not os.path.exists("als_model.pkl"):
    raise RuntimeError(
        "ALS model file not found. Run " "`python -m src.models.als_baseline` first."
    )


with open("als_model.pkl", "rb") as f:
    als_data = pickle.load(f)

user_factors = als_data["user_factors"]
item_factors = als_data["item_factors"]

# Load mappings saved during ALS training
with open("als_user_mapping.pkl", "rb") as f:
    user_mapping = pickle.load(f)
with open("als_item_mapping.pkl", "rb") as f:
    item_mapping = pickle.load(f)
# Load NMF model
with open("nmf_model.pkl", "rb") as f:
    nmf = pickle.load(f)

# Reverse item mapping for index → item_id
reverse_item_mapping = {idx: item_id for item_id, idx in item_mapping.items()}

# -----------------------------------------------------------
# Endpoints
# -----------------------------------------------------------


@app.get("/recommend_svd")
def recommend_svd(user_id: int, n: int = 5):
    """Recommend movies using the SVD (TruncatedSVD) model."""
    if user_id not in user_item.index:
        return {"error": f"User {user_id} not found in dataset"}

    # Transform this user's vector
    user_vector = user_item.loc[[user_id]]
    user_factors_svd = svd.transform(user_vector)

    # Predict scores for all items
    item_factors_svd = svd.components_.T
    scores = user_factors_svd @ item_factors_svd.T
    scores = pd.Series(scores.flatten(), index=user_item.columns)

    # Get top-N items
    top_n = scores.sort_values(ascending=False).head(n).index.tolist()
    recommended = movies[movies["movie_id"].isin(top_n)]["title"].tolist()

    return {"user_id": user_id, "recommendations": recommended}


@app.get("/recommend_als")
def recommend_als(user_id: int, n: int = 5):
    """Recommend movies using the ALS (implicit feedback) model."""
    if user_id not in user_mapping:
        return {"error": f"User {user_id} not found in training set"}

    uidx = user_mapping[user_id]
    scores = user_factors[uidx] @ item_factors.T  # shape: (n_items,)

    top_indices = np.argsort(-scores)[:n]
    top_item_ids = [reverse_item_mapping[i] for i in top_indices]

    recommended = movies[movies["movie_id"].isin(top_item_ids)]["title"].tolist()

    return {"user_id": user_id, "recommendations": recommended}


@app.get("/recommend_nmf")
def recommend_nmf(user_id: int, n: int = 5):
    if user_id not in user_item.index:
        return {"error": f"User {user_id} not found in dataset"}

    # NMF transform is similar to SVD
    user_vector = user_item.loc[[user_id]]
    user_factors_nmf = nmf.transform(user_vector)
    item_factors_nmf = nmf.components_.T

    scores = user_factors_nmf @ item_factors_nmf.T
    scores = pd.Series(scores.flatten(), index=user_item.columns)

    top_n = scores.sort_values(ascending=False).head(n).index.tolist()
    recommended = movies[movies["movie_id"].isin(top_n)]["title"].tolist()

    return {"user_id": user_id, "recommendations": recommended}
