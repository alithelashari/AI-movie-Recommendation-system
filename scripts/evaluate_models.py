"""
Script to evaluate recommendation models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import logging
import joblib
from src.models.collaborative_filtering import CollaborativeFilteringModel
from src.evaluation.metrics import ModelEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model, test_data, model_name):
    """Evaluate a single model"""
    logger.info(f"\n=== Evaluating {model_name} ===")
    
    evaluator = ModelEvaluator(model, test_data)
    
    # Rating prediction metrics
    rating_results = evaluator.evaluate_rating_prediction()
    logger.info(f"RMSE: {rating_results['RMSE']:.4f}")
    logger.info(f"MAE: {rating_results['MAE']:.4f}")
    
    # Ranking metrics
    ranking_results = evaluator.evaluate_ranking(k_values=[5, 10, 20])
    
    for k, metrics in ranking_results.items():
        logger.info(f"\nMetrics @ {k}:")
        for metric_name, value in metrics.items():
            logger.info(f"  {metric_name}: {value:.4f}")
    
    return {
        "model": model_name,
        "rating_metrics": rating_results,
        "ranking_metrics": ranking_results
    }


def main(
    data_path="data/processed",
    model_dir="models/saved_models"
):
    """
    Evaluate trained models
    
    Args:
        data_path: Path to processed data
        model_dir: Directory with saved models
    """
    logger.info("Starting model evaluation...")
    
    # Load test data
    logger.info("Loading test data...")
    test_ratings = pd.read_csv(os.path.join(data_path, "test_ratings.csv"))
    logger.info(f"Loaded {len(test_ratings)} test samples")
    
    results = []
    
    # Evaluate collaborative filtering models
    cf_algorithms = ["svd", "nmf", "knnbasic", "knnwithmeans"]
    
    for algo in cf_algorithms:
        model_path = os.path.join(model_dir, f"cf_{algo}.pkl")
        
        if os.path.exists(model_path):
            logger.info(f"\nLoading {algo.upper()} model...")
            model = CollaborativeFilteringModel(algorithm=algo.upper())
            model.load(model_path)
            
            result = evaluate_model(model, test_ratings, f"CF-{algo.upper()}")
            results.append(result)
        else:
            logger.warning(f"Model not found: {model_path}")
    
    # Print summary
    logger.info("\n" + "="*50)
    logger.info("EVALUATION SUMMARY")
    logger.info("="*50)
    
    for result in results:
        logger.info(f"\n{result['model']}:")
        logger.info(f"  RMSE: {result['rating_metrics']['RMSE']:.4f}")
        logger.info(f"  MAE: {result['rating_metrics']['MAE']:.4f}")
        logger.info(f"  Precision@10: {result['ranking_metrics'][10]['Precision']:.4f}")
        logger.info(f"  Recall@10: {result['ranking_metrics'][10]['Recall']:.4f}")
    
    logger.info("\nEvaluation complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate recommendation models")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/processed",
        help="Path to processed data"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/saved_models",
        help="Directory with saved models"
    )
    
    args = parser.parse_args()
    
    main(args.data_path, args.model_dir)
