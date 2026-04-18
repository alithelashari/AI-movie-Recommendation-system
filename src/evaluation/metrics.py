"""
Evaluation metrics for recommendation systems
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error
import logging

logger = logging.getLogger(__name__)


class RecommendationMetrics:
    """Calculate evaluation metrics for recommendation systems"""
    
    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Square Error
        
        Args:
            y_true: True ratings
            y_pred: Predicted ratings
            
        Returns:
            RMSE value
        """
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error
        
        Args:
            y_true: True ratings
            y_pred: Predicted ratings
            
        Returns:
            MAE value
        """
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def precision_at_k(
        recommended: List[int],
        relevant: List[int],
        k: int
    ) -> float:
        """
        Calculate Precision@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Precision@K value
        """
        if k == 0:
            return 0.0
        
        recommended_at_k = recommended[:k]
        relevant_set = set(relevant)
        
        num_relevant = sum(1 for item in recommended_at_k if item in relevant_set)
        
        return num_relevant / k
    
    @staticmethod
    def recall_at_k(
        recommended: List[int],
        relevant: List[int],
        k: int
    ) -> float:
        """
        Calculate Recall@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Recall@K value
        """
        if len(relevant) == 0:
            return 0.0
        
        recommended_at_k = recommended[:k]
        relevant_set = set(relevant)
        
        num_relevant = sum(1 for item in recommended_at_k if item in relevant_set)
        
        return num_relevant / len(relevant)
    
    @staticmethod
    def f1_at_k(
        recommended: List[int],
        relevant: List[int],
        k: int
    ) -> float:
        """
        Calculate F1-Score@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            F1@K value
        """
        precision = RecommendationMetrics.precision_at_k(recommended, relevant, k)
        recall = RecommendationMetrics.recall_at_k(recommended, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def ndcg_at_k(
        recommended: List[int],
        relevant: List[int],
        k: int,
        relevance_scores: Dict[int, float] = None
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider
            relevance_scores: Optional dictionary of relevance scores
            
        Returns:
            NDCG@K value
        """
        if k == 0 or len(relevant) == 0:
            return 0.0
        
        recommended_at_k = recommended[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(recommended_at_k):
            if item in relevant:
                relevance = relevance_scores.get(item, 1.0) if relevance_scores else 1.0
                dcg += relevance / np.log2(i + 2)  # i+2 because index starts at 0
        
        # Calculate IDCG (Ideal DCG)
        if relevance_scores:
            ideal_relevances = sorted(
                [relevance_scores.get(item, 1.0) for item in relevant],
                reverse=True
            )[:k]
        else:
            ideal_relevances = [1.0] * min(k, len(relevant))
        
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevances))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def coverage(
        all_recommendations: List[List[int]],
        all_items: List[int]
    ) -> float:
        """
        Calculate catalog coverage
        
        Args:
            all_recommendations: List of recommendation lists
            all_items: List of all available items
            
        Returns:
            Coverage ratio
        """
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)
        
        return len(recommended_items) / len(all_items)
    
    @staticmethod
    def diversity(recommendations: List[List[int]]) -> float:
        """
        Calculate diversity of recommendations
        
        Args:
            recommendations: List of recommendation lists
            
        Returns:
            Average pairwise diversity
        """
        if len(recommendations) < 2:
            return 0.0
        
        diversities = []
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                set_i = set(recommendations[i])
                set_j = set(recommendations[j])
                
                # Jaccard distance
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                
                if union > 0:
                    diversity = 1 - (intersection / union)
                    diversities.append(diversity)
        
        return np.mean(diversities) if diversities else 0.0


class ModelEvaluator:
    """Evaluate recommendation models"""
    
    def __init__(self, model, test_data: pd.DataFrame):
        """
        Initialize evaluator
        
        Args:
            model: Recommendation model
            test_data: Test dataset
        """
        self.model = model
        self.test_data = test_data
        self.metrics = RecommendationMetrics()
    
    def evaluate_rating_prediction(self) -> Dict[str, float]:
        """
        Evaluate rating prediction accuracy
        
        Returns:
            Dictionary with RMSE and MAE
        """
        logger.info("Evaluating rating prediction...")
        
        y_true = []
        y_pred = []
        
        for _, row in self.test_data.iterrows():
            try:
                pred = self.model.predict(row["user_id"], row["movie_id"])
                y_true.append(row["rating"])
                y_pred.append(pred)
            except:
                continue
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        results = {
            "RMSE": self.metrics.rmse(y_true, y_pred),
            "MAE": self.metrics.mae(y_true, y_pred)
        }
        
        logger.info(f"Rating prediction results: {results}")
        return results
    
    def evaluate_ranking(
        self,
        k_values: List[int] = [5, 10, 20],
        relevance_threshold: float = 4.0
    ) -> Dict[str, Dict[int, float]]:
        """
        Evaluate ranking quality
        
        Args:
            k_values: List of K values to evaluate
            relevance_threshold: Rating threshold for relevance
            
        Returns:
            Dictionary with metrics for each K
        """
        logger.info("Evaluating ranking quality...")
        
        results = {k: {"Precision": [], "Recall": [], "F1": [], "NDCG": []} 
                  for k in k_values}
        
        # Group by user
        for user_id, group in self.test_data.groupby("user_id"):
            # Get relevant items (highly rated)
            relevant_items = group[group["rating"] >= relevance_threshold]["movie_id"].tolist()
            
            if len(relevant_items) == 0:
                continue
            
            # Get recommendations
            try:
                rated_movies = group["movie_id"].tolist()
                # This is simplified - in practice, use training data
                recommendations = self.model.recommend(
                    user_id,
                    pd.DataFrame({"movie_id": range(1, 1000)}),
                    rated_movies,
                    n=max(k_values)
                )
                recommended_ids = [movie_id for movie_id, _ in recommendations]
                
                # Calculate metrics for each K
                for k in k_values:
                    results[k]["Precision"].append(
                        self.metrics.precision_at_k(recommended_ids, relevant_items, k)
                    )
                    results[k]["Recall"].append(
                        self.metrics.recall_at_k(recommended_ids, relevant_items, k)
                    )
                    results[k]["F1"].append(
                        self.metrics.f1_at_k(recommended_ids, relevant_items, k)
                    )
                    results[k]["NDCG"].append(
                        self.metrics.ndcg_at_k(recommended_ids, relevant_items, k)
                    )
            except:
                continue
        
        # Average results
        final_results = {}
        for k in k_values:
            final_results[k] = {
                metric: np.mean(values) if values else 0.0
                for metric, values in results[k].items()
            }
        
        logger.info(f"Ranking results: {final_results}")
        return final_results
