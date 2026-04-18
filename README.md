# AI Movie Recommendation System

A semester project for AI course implementing an intelligent movie recommendation system using collaborative filtering, content-based filtering, and hybrid approaches.

## Project Overview

This project implements a comprehensive movie recommendation system that leverages multiple AI techniques to provide personalized movie suggestions to users. The system combines collaborative filtering, content-based filtering, and deep learning approaches to deliver accurate recommendations.

## Features

- **Collaborative Filtering**: User-based and item-based recommendations
- **Content-Based Filtering**: Recommendations based on movie features (genres, cast, directors)
- **Hybrid Approach**: Combines multiple recommendation strategies
- **Deep Learning Models**: Neural collaborative filtering and embedding-based models
- **RESTful API**: Flask-based API for serving recommendations
- **Web Interface**: Simple UI for interacting with the recommendation system
- **Evaluation Metrics**: Comprehensive evaluation using RMSE, MAE, Precision@K, Recall@K

## Architecture

```
├── data/                   # Data storage
│   ├── raw/               # Raw datasets
│   └── processed/         # Processed and cleaned data
├── src/                   # Source code
│   ├── data/             # Data processing modules
│   ├── models/           # ML/DL model implementations
│   ├── features/         # Feature engineering
│   ├── evaluation/       # Model evaluation
│   └── api/              # API endpoints
├── notebooks/            # Jupyter notebooks for exploration
├── models/              # Saved models and checkpoints
├── tests/               # Unit and integration tests
├── scripts/             # Utility scripts
└── config/              # Configuration files
```

## Technology Stack

- **Python 3.8+**
- **Machine Learning**: scikit-learn, surprise
- **Deep Learning**: TensorFlow/Keras or PyTorch
- **Data Processing**: pandas, numpy
- **API**: Flask, Flask-RESTful
- **Visualization**: matplotlib, seaborn
- **Testing**: pytest

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <project-directory>
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download datasets:
```bash
python scripts/download_data.py
```

5. Preprocess data:
```bash
python scripts/preprocess_data.py
```

## Usage

### Training Models

Train all models:
```bash
python scripts/train_models.py
```

Train specific model:
```bash
python scripts/train_models.py --model collaborative
```

### Running the API

Start the Flask API server:
```bash
python src/api/app.py
```

The API will be available at `http://localhost:5000`

### API Endpoints

- `GET /api/recommendations/<user_id>` - Get recommendations for a user
- `POST /api/rate` - Submit a movie rating
- `GET /api/movies/<movie_id>` - Get movie details
- `GET /api/search?q=<query>` - Search for movies

### Evaluation

Run evaluation on test set:
```bash
python scripts/evaluate_models.py
```

## Project Structure Details

### Data Pipeline
1. Data collection and loading
2. Data cleaning and preprocessing
3. Feature engineering
4. Train-test split
5. Model training
6. Evaluation and validation

### Models Implemented

1. **Collaborative Filtering**
   - User-based CF
   - Item-based CF
   - Matrix Factorization (SVD, NMF)

2. **Content-Based Filtering**
   - TF-IDF based similarity
   - Genre and metadata matching

3. **Hybrid Models**
   - Weighted hybrid
   - Switching hybrid

4. **Deep Learning**
   - Neural Collaborative Filtering (NCF)
   - Autoencoder-based recommendations

## Evaluation Metrics

- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Precision@K
- Recall@K
- F1-Score@K
- Normalized Discounted Cumulative Gain (NDCG)

## Dataset

This project uses the MovieLens dataset (configurable for different sizes: 100K, 1M, 20M).

## Future Enhancements

- [ ] Real-time recommendation updates
- [ ] A/B testing framework
- [ ] Cold-start problem solutions
- [ ] Explainable recommendations
- [ ] Multi-modal recommendations (trailers, posters)
- [ ] Social features integration

## Contributing

This is a semester project. For academic integrity, please do not copy directly.

## License

MIT License - See LICENSE file for details

## Authors

- [Your Name] - [Your Email]

## Acknowledgments

- Course Instructor: [Instructor Name]
- Dataset: MovieLens by GroupLens Research
- References: [Add relevant papers and resources]

## Contact

For questions or feedback, please contact [your-email@example.com]
