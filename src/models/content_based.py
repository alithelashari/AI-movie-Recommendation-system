"""
Content-Based Filtering Model
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class ContentBasedModel:
    """Content-based recommendation model"""
    
    def __init__(self, similarity_metric: str = "cosine"):
        """
        Initialize content-based model
        
        Args:
            similarity_metric: Similarity metric (cosine, euclidean)
        """
        self.similarity_metric = similarity_metric
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.movie_features = None
        self.similarity_matrix = None
        self.movie_ids = None
        self.is_trained = False
        
    def _extract_features(self, movies: pd.DataFrame) -> np.ndarray:
        """
        Extract features from movie metadata
        
        Args:
            movies: DataFrame with movie information
            
        Returns:
            Feature matrix
        """
        # Combine text features
        if "genres" in movies.columns:
            # For MovieLens 1M format
            movies["features"] = movies["title"] + " " + movies["genres"].fillna("")
        else:
            # For MovieLens 100K format - combine genre columns
            genre_cols = [col for col in movies.columns if col not in 
                         ["movie_id", "title", "release_date", "video_release_date", 
                          "imdb_url", "unknown"]]
            movies["features"] = movies["title"] + " " + movies[genre_cols].apply(
                lambda row: " ".join([col for col, val in row.items() if val == 1]),
                axis=1
            )
        
        # Create TF-IDF features
        features = self.vectorizer.fit_transform(movies["features"])
        return features.toarray()
    
    def train(self, movies: pd.DataFrame):
        """
        Train the content-based model
        
        Args:
            movies: DataFrame with movie information
        """
        logger.info("Training content-based model...")
        
        self.movie_ids = movies["movie_id"].values
        self.movie_features = self._extract_features(movies)
        
        # Compute similarity matrix
        if self.similarity_metric == "cosine":
            self.similarity_matrix = cosine_similarity(self.movie_features)
        elif self.similarity_metric == "euclidean":
            distances = euclidean_distances(self.movie_features)
            # Convert distances to similarities
            self.similarity_matrix = 1 / (1 + distances)
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
        
        self.is_trained = True
        logger.info("Content-based model training completed")
    
    def get_similar_movies(
        self,
        movie_id: int,
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Get similar movies based on content
        
        Args:
            movie_id: Movie ID
            n: Number of similar movies to return
            
        Returns:
            List of (movie_id, similarity_score) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Find movie index
        try:
            movie_idx = np.where(self.movie_ids == movie_id)[0][0]
        except IndexError:
            logger.warning(f"Movie ID {movie_id} not found")
            return []
        
        # Get similarity scores
        similarities = self.similarity_matrix[movie_idx]
        
        # Get top N similar movies (excluding the movie itself)
        similar_indices = np.argsort(similarities)[::-1][1:n+1]
        similar_movies = [
            (self.movie_ids[idx], similarities[idx])
            for idx in similar_indices
        ]
        
        return similar_movies
    
    def recommend(
        self,
        user_ratings: pd.DataFrame,
        n: int = 10,
        min_rating: float = 4.0
    ) -> List[Tuple[int, float]]:
        """
        Recommend movies based on user's highly-rated movies
        
        Args:
            user_ratings: DataFrame with user's ratings
            n: Number of recommendations
            min_rating: Minimum rating to consider as "liked"
            
        Returns:
            List of (movie_id, score) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get movies user liked
        liked_movies = user_ratings[user_ratings["rating"] >= min_rating]["movie_id"].values
        
        if len(liked_movies) == 0:
            logger.warning("No highly-rated movies found for user")
            return []
        
        # Aggregate recommendations from all liked movies
        recommendations = {}
        
        for movie_id in liked_movies:
            similar_movies = self.get_similar_movies(movie_id, n=n*2)
            
            for sim_movie_id, score in similar_movies:
                if sim_movie_id not in liked_movies:
                    if sim_movie_id in recommendations:
                        recommendations[sim_movie_id] += score
                    else:
                        recommendations[sim_movie_id] = score
        
        # Sort and return top N
        sorted_recs = sorted(
            recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recs[:n]
    
    def get_movie_profile(self, movie_id: int) -> np.ndarray:
        """
        Get feature vector for a movie
        
        Args:
            movie_id: Movie ID
            
        Returns:
            Feature vector
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            movie_idx = np.where(self.movie_ids == movie_id)[0][0]
            return self.movie_features[movie_idx]
        except IndexError:
            logger.warning(f"Movie ID {movie_id} not found")
            return None
