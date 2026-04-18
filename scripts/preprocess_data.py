"""
Script to preprocess movie recommendation data
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import logging
from src.data.data_loader import DataLoader
from src.data.preprocessor import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_data(
    dataset_size="100k",
    raw_path="data/raw",
    processed_path="data/processed",
    test_size=0.2
):
    """
    Preprocess movie recommendation data
    
    Args:
        dataset_size: Size of dataset to process
        raw_path: Path to raw data
        processed_path: Path to save processed data
        test_size: Test set proportion
    """
    logger.info("Starting data preprocessing...")
    
    # Create output directory
    os.makedirs(processed_path, exist_ok=True)
    
    # Load data
    loader = DataLoader(raw_path)
    ratings, movies = loader.load_movielens(dataset_size)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(random_seed=42)
    
    # Clean ratings
    ratings = preprocessor.clean_ratings(ratings)
    
    # Filter sparse data
    ratings = preprocessor.filter_sparse_data(
        ratings,
        min_user_ratings=20,
        min_movie_ratings=20
    )
    
    # Split data
    train_ratings, test_ratings = preprocessor.split_data(
        ratings,
        test_size=test_size,
        stratify_by_user=True
    )
    
    # Save processed data
    logger.info("Saving processed data...")
    
    train_ratings.to_csv(
        os.path.join(processed_path, "train_ratings.csv"),
        index=False
    )
    test_ratings.to_csv(
        os.path.join(processed_path, "test_ratings.csv"),
        index=False
    )
    movies.to_csv(
        os.path.join(processed_path, "movies.csv"),
        index=False
    )
    
    # Print statistics
    logger.info("\n=== Data Statistics ===")
    logger.info(f"Total ratings: {len(ratings)}")
    logger.info(f"Train ratings: {len(train_ratings)}")
    logger.info(f"Test ratings: {len(test_ratings)}")
    logger.info(f"Number of users: {ratings['user_id'].nunique()}")
    logger.info(f"Number of movies: {ratings['movie_id'].nunique()}")
    logger.info(f"Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")
    logger.info(f"Average rating: {ratings['rating'].mean():.2f}")
    logger.info(f"Sparsity: {1 - len(ratings) / (ratings['user_id'].nunique() * ratings['movie_id'].nunique()):.4f}")
    
    logger.info("\nPreprocessing complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess movie data")
    parser.add_argument(
        "--size",
        type=str,
        default="100k",
        help="Dataset size"
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default="data/raw",
        help="Path to raw data"
    )
    parser.add_argument(
        "--processed-path",
        type=str,
        default="data/processed",
        help="Path to save processed data"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set proportion"
    )
    
    args = parser.parse_args()
    
    preprocess_data(
        args.size,
        args.raw_path,
        args.processed_path,
        args.test_size
    )
