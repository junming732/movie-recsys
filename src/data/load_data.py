"""
Data loading utilities for MovieLens 100k dataset.
Downloads automatically on first run and parses into pandas DataFrames.
"""

import os
import zipfile

import pandas as pd
import requests

DATA_URL = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = "data/ml-100k"


def download_movielens() -> None:
    """Download and extract MovieLens 100k dataset if not already present."""
    if not os.path.exists(DATA_DIR):
        os.makedirs("data", exist_ok=True)
        print("Downloading MovieLens 100k...")
        r = requests.get(DATA_URL)
        with open("data/ml-100k.zip", "wb") as f:
            f.write(r.content)
        with zipfile.ZipFile("data/ml-100k.zip", "r") as zip_ref:
            zip_ref.extractall("data")
        print("MovieLens downloaded and extracted.")


def load_ratings() -> pd.DataFrame:
    """Load user-item ratings as pandas DataFrame."""
    download_movielens()
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "u.data"),
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    return ratings


def load_movies() -> pd.DataFrame:
    """Load movie metadata (id and title)."""
    download_movielens()
    movies = pd.read_csv(
        os.path.join(DATA_DIR, "u.item"),
        sep="|",
        encoding="latin-1",
        names=["movie_id", "title"],
        usecols=[0, 1],
    )
    return movies
