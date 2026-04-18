"""
Feature engineering for movie recommendations
"""

import pandas as pd
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Create features for recommendation models"""
    
    @staticmethod
    def extract_temporal_features(ratings: pd.DataFrame) -> pd.DataFrame:
        """
        Extract temporal features from timestamps
        
        Args:
            ratings: Ratings DataFrame with timestamp column
            
        Returns:
            DataFrame with temporal features
        """
        ratings = ratings.copy()
        
        # Convert timestamp to datetime
        ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")
        
        # Extract features
        ratings["year"] = ratings["datetime"].dt.year
        ratings["month"] = ratings["datetime"].dt.month
        ratings["day_of_week"] = ratings["datetime"].dt.dayofweek
        ratings["hour"] = ratings["datetime"].dt.hour
        
        return ratings
    
    @staticmethod
    def create_user_features(ratings: pd.DataFrame) -> pd.DataFrame:
        """
        Create user-level features
        
        Args:
            ratings: Ratings DataFrame
            
        Returns:
            DataFrame with user features
        """
        user_features = ratings.groupby("user_id").agg({
            "rating": ["mean", "std", "count"],
            "movie_id": "nunique"
        }).reset_index()
        
        user_features.columns = [
            "user_id", "avg_rating", "rating_std", 
            "num_ratings", "num_unique_movies"
        ]
        
        # Fill NaN std with 0
        user_features["rating_std"] = user_features["rating_std"].fillna(0)
        
        return user_features
    
    @staticmethod
    def create_movie_features(ratings: pd.DataFrame) -> pd.DataFrame:
        """
        Create movie-level features
        
        Args:
            ratings: Ratings DataFrame
            
        Returns:
            DataFrame with movie features
        """
        movie_features = ratings.groupby("movie_id").agg({
            "rating": ["mean", "std", "count"],
            "user_id": "nunique"
        }).reset_index()
        
        movie_features.columns = [
            "movie_id", "avg_rating", "rating_std",
            "num_ratings", "num_unique_users"
        ]
        
        # Fill NaN std with 0
        movie_features["rating_std"] = movie_features["rating_std"].fillna(0)
        
        return movie_features
    
    @staticmethod
    def create_interaction_features(
        ratings: pd.DataFrame,
        user_features: pd.DataFrame,
        movie_features: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create user-movie interaction features
        
        Args:
            ratings: Ratings DataFrame
            user_features: User features DataFrame
            movie_features: Movie features DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        # Merge features
        data = ratings.merge(user_features, on="user_id", how="left")
        data = data.merge(movie_features, on="movie_id", how="left", suffixes=("_user", "_movie"))
        
        # Create interaction features
        data["rating_diff_user"] = data["rating"] - data["avg_rating_user"]
        data["rating_diff_movie"] = data["rating"] - data["avg_rating_movie"]
        
        return data
    
    @staticmethod
    def extract_genre_features(movies: pd.DataFrame) -> pd.DataFrame:
        """
        Extract genre features from movies
        
        Args:
            movies: Movies DataFrame
            
        Returns:
            DataFrame with genre features
        """
        # Identify genre columns
        genre_cols = [col for col in movies.columns if col not in 
                     ["movie_id", "title", "release_date", "video_release_date", 
                      "imdb_url", "unknown", "genres"]]
        
        if "genres" in movies.columns:
            # MovieLens 1M format - split genres
            movies_copy = movies.copy()
            genres = movies_copy["genres"].str.get_dummies(sep="|")
            movies_copy = pd.concat([movies_copy, genres], axis=1)
            return movies_copy
        else:
            # MovieLens 100K format - already has genre columns
            return movies
