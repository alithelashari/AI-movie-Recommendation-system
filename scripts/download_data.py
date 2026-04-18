"""
Script to download MovieLens dataset
"""

import os
import requests
import zipfile
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dataset URLs
DATASETS = {
    "100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "10m": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
    "20m": "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
}


def download_dataset(size="100k", data_dir="data/raw"):
    """
    Download MovieLens dataset
    
    Args:
        size: Dataset size (100k, 1m, 10m, 20m)
        data_dir: Directory to save data
    """
    if size not in DATASETS:
        raise ValueError(f"Invalid size. Choose from: {list(DATASETS.keys())}")
    
    # Create directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    url = DATASETS[size]
    filename = f"ml-{size}.zip"
    filepath = os.path.join(data_dir, filename)
    
    logger.info(f"Downloading MovieLens {size} dataset...")
    logger.info(f"URL: {url}")
    
    # Download file
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 8192
    downloaded = 0
    
    with open(filepath, 'wb') as f:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    progress = (downloaded / total_size) * 100
                    print(f"\rProgress: {progress:.1f}%", end='')
    
    print()  # New line after progress
    logger.info(f"Downloaded to {filepath}")
    
    # Extract zip file
    logger.info("Extracting files...")
    with zipfile.ZipFile(filepath, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    
    logger.info(f"Extraction complete. Data saved to {data_dir}")
    
    # Remove zip file
    os.remove(filepath)
    logger.info("Cleaned up zip file")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download MovieLens dataset")
    parser.add_argument(
        "--size",
        type=str,
        default="100k",
        choices=["100k", "1m", "10m", "20m"],
        help="Dataset size to download"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory to save data"
    )
    
    args = parser.parse_args()
    
    download_dataset(args.size, args.data_dir)
