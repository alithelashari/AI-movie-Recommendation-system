"""
Script to train recommendation models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import logging
import joblib
from src.models.collaborative_filtering import CollaborativeFilteringModel
from src.models.content_based import ContentBasedModel
from src.models.deep_learning import DeepLearningRecommender

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_collaborative_filtering(train_ratings, model_dir):
    """Train collaborative filtering models"""
    logger.info("\n=== Training Collaborative Filtering Models ===")
    
    algorithms = ["SVD", "NMF", "KNNBasic", "KNNWithMeans"]
    
    for algo in algorithms:
        logger.info(f"\nTraining {algo}...")
        
        model = CollaborativeFilteringModel(algorithm=algo)
        model.train(train_ratings)
        
        # Save model
        model_path = os.path.join(model_dir, f"cf_{algo.lower()}.pkl")
        model.save(model_path)
        
        logger.info(f"Saved {algo} model to {model_path}")


def train_content_based(movies, model_dir):
    """Train content-based model"""
    logger.info("\n=== Training Content-Based Model ===")
    
    model = ContentBasedModel(similarity_metric="cosine")
    model.train(movies)
    
    # Save model
    model_path = os.path.join(model_dir, "content_based.pkl")
    joblib.dump(model, model_path)
    
    logger.info(f"Saved content-based model to {model_path}")


def train_deep_learning(train_ratings, model_dir):
    """Train deep learning model"""
    logger.info("\n=== Training Deep Learning Model ===")
    
    model = DeepLearningRecommender(
        model_type="NCF",
        embedding_dim=50,
        hidden_layers=[128, 64, 32],
        dropout_rate=0.2,
        learning_rate=0.001
    )
    
    model.train(
        train_ratings,
        epochs=20,
        batch_size=256,
        validation_split=0.1
    )
    
    # Save model
    model_path = os.path.join(model_dir, "deep_learning_ncf")
    model.save(model_path)
    
    logger.info(f"Saved deep learning model to {model_path}")


def main(
    data_path="data/processed",
    model_dir="models/saved_models",
    train_all=True,
    model_type=None
):
    """
    Train recommendation models
    
    Args:
        data_path: Path to processed data
        model_dir: Directory to save models
        train_all: Train all models
        model_type: Specific model to train
    """
    logger.info("Starting model training...")
    
    # Create model directory
    os.makedirs(model_dir, exist_ok=True)
    
    # Load data
    logger.info("Loading data...")
    train_ratings = pd.read_csv(os.path.join(data_path, "train_ratings.csv"))
    movies = pd.read_csv(os.path.join(data_path, "movies.csv"))
    
    logger.info(f"Loaded {len(train_ratings)} training samples")
    
    # Train models
    if train_all or model_type == "collaborative":
        train_collaborative_filtering(train_ratings, model_dir)
    
    if train_all or model_type == "content":
        train_content_based(movies, model_dir)
    
    if train_all or model_type == "deep":
        train_deep_learning(train_ratings, model_dir)
    
    logger.info("\n=== Training Complete ===")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train recommendation models")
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
        help="Directory to save models"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["collaborative", "content", "deep", "all"],
        default="all",
        help="Model type to train"
    )
    
    args = parser.parse_args()
    
    train_all = args.model == "all"
    model_type = None if train_all else args.model
    
    main(args.data_path, args.model_dir, train_all, model_type)
