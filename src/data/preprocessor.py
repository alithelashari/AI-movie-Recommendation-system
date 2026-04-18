"""
Data preprocessing utilities
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess and clean movie recommendation data"""
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize preprocessor
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        
    def clean_ratings(self, ratings: pd.DataFrame) -> pd.DataFrame:
        """
        Clean ratings data
        
        Args:
            ratings: Raw ratings DataFrame
            
        Returns:
            Cleaned ratings DataFrame
        """
        logger.info("Cleaning ratings data...")
        
        # Remove duplicates
        ratings = ratings.drop_duplicates(subset=["user_id", "movie_id"])
        
        # Remove invalid ratings
        ratings = ratings[ratings["rating"] > 0]
        
        # Sort by timestamp
        ratings = ratings.sort_values("timestamp")
        
        logger.info(f"Cleaned ratings: {len(ratings)} records")
        return ratings
    
    def filter_sparse_data(
        self,
        ratings: pd.DataFrame,
        min_user_ratings: int = 20,
        min_movie_ratings: int = 20
    ) -> pd.DataFrame:
        """
        Filter out sparse users and movies
        
        Args:
            ratings: Ratings DataFrame
            min_user_ratings: Minimum ratings per user
            min_movie_ratings: Minimum ratings per movie
            
        Returns:
            Filtered ratings DataFrame
        """
        logger.info("Filtering sparse data...")
        
        # Filter users
        user_counts = ratings["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user_ratings].index
        ratings = ratings[ratings["user_id"].isin(valid_users)]
        
        # Filter movies
        movie_counts = ratings["movie_id"].value_counts()
        valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
        ratings = ratings[ratings["movie_id"].isin(valid_movies)]
        
        logger.info(f"After filtering: {len(ratings)} ratings")
        return ratings
    
    def split_data(
        self,
        ratings: pd.DataFrame,
        test_size: float = 0.2,
        stratify_by_user: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets
        
        Args:
            ratings: Ratings DataFrame
            test_size: Proportion of test set
            stratify_by_user: Whether to stratify by user
            
        Returns:
            Tuple of (train_df, test_df)
        """
        logger.info(f"Splitting data (test_size={test_size})...")
        
        if stratify_by_user:
            # Ensure each user has data in both train and test
            train_list = []
            test_list = []
            
            for user_id, group in ratings.groupby("user_id"):
                if len(group) >= 2:
                    user_train, user_test = train_test_split(
                        group,
                        test_size=test_size,
                        random_state=self.random_seed
                    )
                    train_list.append(user_train)
                    test_list.append(user_test)
                else:
                    train_list.append(group)
            
            train_df = pd.concat(train_list, ignore_index=True)
            test_df = pd.concat(test_list, ignore_index=True)
        else:
            train_df, test_df = train_test_split(
                ratings,
                test_size=test_size,
                random_state=self.random_seed
            )
        
        logger.info(f"Train: {len(train_df)}, Test: {len(test_df)}")
        return train_df, test_df
    
    def normalize_ratings(
        self,
        ratings: pd.DataFrame,
        method: str = "user_mean"
    ) -> pd.DataFrame:
        """
        Normalize ratings
        
        Args:
            ratings: Ratings DataFrame
            method: Normalization method (user_mean, global_mean, min_max)
            
        Returns:
            Normalized ratings DataFrame
        """
        logger.info(f"Normalizing ratings using {method}...")
        
        ratings = ratings.copy()
        
        if method == "user_mean":
            user_means = ratings.groupby("user_id")["rating"].transform("mean")
            ratings["normalized_rating"] = ratings["rating"] - user_means
        elif method == "global_mean":
            global_mean = ratings["rating"].mean()
            ratings["normalized_rating"] = ratings["rating"] - global_mean
        elif method == "min_max":
            min_rating = ratings["rating"].min()
            max_rating = ratings["rating"].max()
            ratings["normalized_rating"] = (
                (ratings["rating"] - min_rating) / (max_rating - min_rating)
            )
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return ratings
    
    def create_negative_samples(
        self,
        ratings: pd.DataFrame,
        num_negatives: int = 4
    ) -> pd.DataFrame:
        """
        Create negative samples for implicit feedback
        
        Args:
            ratings: Ratings DataFrame
            num_negatives: Number of negative samples per positive
            
        Returns:
            DataFrame with positive and negative samples
        """
        logger.info("Creating negative samples...")
        
        all_movies = set(ratings["movie_id"].unique())
        samples = []
        
        for user_id, group in ratings.groupby("user_id"):
            user_movies = set(group["movie_id"])
            unwatched_movies = list(all_movies - user_movies)
            
            # Add positive samples
            for _, row in group.iterrows():
                samples.append({
                    "user_id": user_id,
                    "movie_id": row["movie_id"],
                    "rating": row["rating"],
                    "label": 1
                })
            
            # Add negative samples
            if len(unwatched_movies) > 0:
                neg_samples = np.random.choice(
                    unwatched_movies,
                    size=min(num_negatives * len(group), len(unwatched_movies)),
                    replace=False
                )
                for movie_id in neg_samples:
                    samples.append({
                        "user_id": user_id,
                        "movie_id": movie_id,
                        "rating": 0,
                        "label": 0
                    })
        
        result = pd.DataFrame(samples)
        logger.info(f"Created {len(result)} samples")
        return result
