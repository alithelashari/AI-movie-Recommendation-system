"""
Data loading utilities for movie recommendation system
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and manage movie and rating datasets"""
    
    def __init__(self, data_path: str = "data/raw"):
        """
        Initialize DataLoader
        
        Args:
            data_path: Path to raw data directory
        """
        self.data_path = data_path
        self.ratings = None
        self.movies = None
        self.users = None
        
    def load_movielens(self, size: str = "100k") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load MovieLens dataset
        
        Args:
            size: Dataset size (100k, 1m, 10m, 20m)
            
        Returns:
            Tuple of (ratings_df, movies_df)
        """
        logger.info(f"Loading MovieLens {size} dataset...")
        
        if size == "100k":
            return self._load_movielens_100k()
        elif size == "1m":
            return self._load_movielens_1m()
        else:
            raise ValueError(f"Unsupported dataset size: {size}")
    
    def _load_movielens_100k(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load MovieLens 100K dataset"""
        ratings_path = os.path.join(self.data_path, "ml-100k", "u.data")
        movies_path = os.path.join(self.data_path, "ml-100k", "u.item")
        
        # Load ratings
        ratings = pd.read_csv(
            ratings_path,
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
            encoding="latin-1"
        )
        
        # Load movies
        movies = pd.read_csv(
            movies_path,
            sep="|",
            names=["movie_id", "title", "release_date", "video_release_date",
                   "imdb_url", "unknown", "Action", "Adventure", "Animation",
                   "Children", "Comedy", "Crime", "Documentary", "Drama",
                   "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
                   "Romance", "Sci-Fi", "Thriller", "War", "Western"],
            encoding="latin-1"
        )
        
        self.ratings = ratings
        self.movies = movies
        
        logger.info(f"Loaded {len(ratings)} ratings and {len(movies)} movies")
        return ratings, movies
    
    def _load_movielens_1m(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load MovieLens 1M dataset"""
        ratings_path = os.path.join(self.data_path, "ml-1m", "ratings.dat")
        movies_path = os.path.join(self.data_path, "ml-1m", "movies.dat")
        
        # Load ratings
        ratings = pd.read_csv(
            ratings_path,
            sep="::",
            names=["user_id", "movie_id", "rating", "timestamp"],
            engine="python",
            encoding="latin-1"
        )
        
        # Load movies
        movies = pd.read_csv(
            movies_path,
            sep="::",
            names=["movie_id", "title", "genres"],
            engine="python",
            encoding="latin-1"
        )
        
        self.ratings = ratings
        self.movies = movies
        
        logger.info(f"Loaded {len(ratings)} ratings and {len(movies)} movies")
        return ratings, movies
    
    def get_user_item_matrix(self) -> pd.DataFrame:
        """
        Create user-item rating matrix
        
        Returns:
            DataFrame with users as rows and movies as columns
        """
        if self.ratings is None:
            raise ValueError("No ratings loaded. Call load_movielens first.")
        
        matrix = self.ratings.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating"
        )
        
        return matrix
    
    def get_statistics(self) -> Dict:
        """
        Get dataset statistics
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.ratings is None or self.movies is None:
            raise ValueError("Data not loaded")
        
        stats = {
            "num_users": self.ratings["user_id"].nunique(),
            "num_movies": self.ratings["movie_id"].nunique(),
            "num_ratings": len(self.ratings),
            "rating_density": len(self.ratings) / (
                self.ratings["user_id"].nunique() * 
                self.ratings["movie_id"].nunique()
            ),
            "avg_rating": self.ratings["rating"].mean(),
            "min_rating": self.ratings["rating"].min(),
            "max_rating": self.ratings["rating"].max(),
            "ratings_per_user": self.ratings.groupby("user_id").size().mean(),
            "ratings_per_movie": self.ratings.groupby("movie_id").size().mean()
        }
        
        return stats
