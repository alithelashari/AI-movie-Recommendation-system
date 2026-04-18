"""
Collaborative Filtering Models
"""

import numpy as np
import pandas as pd
from surprise import SVD, NMF, KNNBasic, KNNWithMeans, Dataset, Reader
from surprise.model_selection import cross_validate
from typing import List, Tuple, Dict
import logging
import joblib

logger = logging.getLogger(__name__)


class CollaborativeFilteringModel:
    """Collaborative filtering recommendation model"""
    
    def __init__(self, algorithm: str = "SVD", **kwargs):
        """
        Initialize collaborative filtering model
        
        Args:
            algorithm: Algorithm name (SVD, NMF, KNNBasic, KNNWithMeans)
            **kwargs: Algorithm-specific parameters
        """
        self.algorithm_name = algorithm
        self.model = self._create_model(algorithm, **kwargs)
        self.is_trained = False
        
    def _create_model(self, algorithm: str, **kwargs):
        """Create surprise algorithm instance"""
        if algorithm == "SVD":
            return SVD(
                n_factors=kwargs.get("n_factors", 100),
                n_epochs=kwargs.get("n_epochs", 20),
                lr_all=kwargs.get("lr_all", 0.005),
                reg_all=kwargs.get("reg_all", 0.02)
            )
        elif algorithm == "NMF":
            return NMF(
                n_factors=kwargs.get("n_factors", 15),
                n_epochs=kwargs.get("n_epochs", 50)
            )
        elif algorithm == "KNNBasic":
            return KNNBasic(
                k=kwargs.get("k", 40),
                sim_options=kwargs.get("sim_options", {"name": "cosine", "user_based": True})
            )
        elif algorithm == "KNNWithMeans":
            return KNNWithMeans(
                k=kwargs.get("k", 40),
                sim_options=kwargs.get("sim_options", {"name": "cosine", "user_based": True})
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def train(self, ratings: pd.DataFrame):
        """
        Train the model
        
        Args:
            ratings: DataFrame with columns [user_id, movie_id, rating]
        """
        logger.info(f"Training {self.algorithm_name} model...")
        
        # Prepare data for Surprise
        reader = Reader(rating_scale=(ratings["rating"].min(), ratings["rating"].max()))
        data = Dataset.load_from_df(
            ratings[["user_id", "movie_id", "rating"]],
            reader
        )
        trainset = data.build_full_trainset()
        
        # Train model
        self.model.fit(trainset)
        self.is_trained = True
        
        logger.info(f"{self.algorithm_name} training completed")
    
    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating for user-movie pair
        
        Args:
            user_id: User ID
            movie_id: Movie ID
            
        Returns:
            Predicted rating
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        prediction = self.model.predict(user_id, movie_id)
        return prediction.est
    
    def recommend(
        self,
        user_id: int,
        movies: pd.DataFrame,
        rated_movies: List[int],
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Get top-N recommendations for a user
        
        Args:
            user_id: User ID
            movies: DataFrame with movie information
            rated_movies: List of movie IDs already rated by user
            n: Number of recommendations
            
        Returns:
            List of (movie_id, predicted_rating) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get all movies not rated by user
        all_movies = set(movies["movie_id"].unique())
        unrated_movies = list(all_movies - set(rated_movies))
        
        # Predict ratings for unrated movies
        predictions = []
        for movie_id in unrated_movies:
            pred_rating = self.predict(user_id, movie_id)
            predictions.append((movie_id, pred_rating))
        
        # Sort by predicted rating and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]
    
    def cross_validate(
        self,
        ratings: pd.DataFrame,
        cv: int = 5,
        measures: List[str] = ["RMSE", "MAE"]
    ) -> Dict:
        """
        Perform cross-validation
        
        Args:
            ratings: DataFrame with ratings
            cv: Number of folds
            measures: Evaluation measures
            
        Returns:
            Dictionary with cross-validation results
        """
        logger.info(f"Performing {cv}-fold cross-validation...")
        
        reader = Reader(rating_scale=(ratings["rating"].min(), ratings["rating"].max()))
        data = Dataset.load_from_df(
            ratings[["user_id", "movie_id", "rating"]],
            reader
        )
        
        results = cross_validate(
            self.model,
            data,
            measures=measures,
            cv=cv,
            verbose=True
        )
        
        return results
    
    def save(self, filepath: str):
        """Save model to file"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from file"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
