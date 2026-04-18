"""
Hybrid Recommendation Model
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class HybridRecommender:
    """Hybrid recommendation system combining multiple approaches"""
    
    def __init__(
        self,
        collaborative_model=None,
        content_based_model=None,
        deep_learning_model=None,
        weights: Dict[str, float] = None
    ):
        """
        Initialize hybrid recommender
        
        Args:
            collaborative_model: Collaborative filtering model
            content_based_model: Content-based model
            deep_learning_model: Deep learning model
            weights: Dictionary of model weights
        """
        self.collaborative_model = collaborative_model
        self.content_based_model = content_based_model
        self.deep_learning_model = deep_learning_model
        
        # Default weights
        if weights is None:
            weights = {
                "collaborative": 0.5,
                "content_based": 0.3,
                "deep_learning": 0.2
            }
        
        # Normalize weights
        total_weight = sum(weights.values())
        self.weights = {k: v / total_weight for k, v in weights.items()}
        
        logger.info(f"Hybrid model initialized with weights: {self.weights}")
    
    def recommend(
        self,
        user_id: int,
        user_ratings: pd.DataFrame,
        all_movies: pd.DataFrame,
        rated_movies: List[int],
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Get hybrid recommendations
        
        Args:
            user_id: User ID
            user_ratings: User's rating history
            all_movies: DataFrame with all movies
            rated_movies: List of already rated movie IDs
            n: Number of recommendations
            
        Returns:
            List of (movie_id, score) tuples
        """
        logger.info(f"Generating hybrid recommendations for user {user_id}")
        
        # Collect recommendations from each model
        all_recommendations = {}
        
        # Collaborative filtering
        if self.collaborative_model and self.weights.get("collaborative", 0) > 0:
            try:
                cf_recs = self.collaborative_model.recommend(
                    user_id, all_movies, rated_movies, n=n*2
                )
                for movie_id, score in cf_recs:
                    if movie_id not in all_recommendations:
                        all_recommendations[movie_id] = {}
                    all_recommendations[movie_id]["collaborative"] = score
            except Exception as e:
                logger.warning(f"Collaborative filtering failed: {e}")
        
        # Content-based
        if self.content_based_model and self.weights.get("content_based", 0) > 0:
            try:
                cb_recs = self.content_based_model.recommend(
                    user_ratings, n=n*2
                )
                for movie_id, score in cb_recs:
                    if movie_id not in all_recommendations:
                        all_recommendations[movie_id] = {}
                    all_recommendations[movie_id]["content_based"] = score
            except Exception as e:
                logger.warning(f"Content-based filtering failed: {e}")
        
        # Deep learning
        if self.deep_learning_model and self.weights.get("deep_learning", 0) > 0:
            try:
                all_movie_ids = all_movies["movie_id"].tolist()
                dl_recs = self.deep_learning_model.recommend(
                    user_id, all_movie_ids, rated_movies, n=n*2
                )
                for movie_id, score in dl_recs:
                    if movie_id not in all_recommendations:
                        all_recommendations[movie_id] = {}
                    all_recommendations[movie_id]["deep_learning"] = score
            except Exception as e:
                logger.warning(f"Deep learning failed: {e}")
        
        # Combine scores using weighted average
        final_scores = []
        for movie_id, scores in all_recommendations.items():
            # Normalize scores from each model to [0, 1]
            normalized_scores = {}
            for model_name, score in scores.items():
                # Simple normalization (can be improved)
                normalized_scores[model_name] = min(max(score / 5.0, 0), 1)
            
            # Calculate weighted average
            weighted_score = sum(
                normalized_scores.get(model_name, 0) * weight
                for model_name, weight in self.weights.items()
            )
            
            final_scores.append((movie_id, weighted_score))
        
        # Sort by score and return top N
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"Generated {len(final_scores)} hybrid recommendations")
        return final_scores[:n]
    
    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating using hybrid approach
        
        Args:
            user_id: User ID
            movie_id: Movie ID
            
        Returns:
            Predicted rating
        """
        predictions = {}
        
        # Get predictions from each model
        if self.collaborative_model:
            try:
                predictions["collaborative"] = self.collaborative_model.predict(
                    user_id, movie_id
                )
            except:
                pass
        
        if self.deep_learning_model:
            try:
                predictions["deep_learning"] = self.deep_learning_model.predict(
                    user_id, movie_id
                ) * 5.0  # Scale to rating range
            except:
                pass
        
        # Weighted average
        if not predictions:
            return 3.0  # Default rating
        
        weighted_pred = sum(
            predictions.get(model_name, 3.0) * weight
            for model_name, weight in self.weights.items()
            if model_name in predictions
        )
        
        return weighted_pred
    
    def update_weights(self, new_weights: Dict[str, float]):
        """
        Update model weights
        
        Args:
            new_weights: New weight dictionary
        """
        total_weight = sum(new_weights.values())
        self.weights = {k: v / total_weight for k, v in new_weights.items()}
        logger.info(f"Updated weights: {self.weights}")
