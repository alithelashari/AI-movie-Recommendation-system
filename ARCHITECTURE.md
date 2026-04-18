# System Architecture - AI Movie Recommendation System

## Overview

This document describes the architecture and design decisions for the AI Movie Recommendation System.

## System Components

### 1. Data Layer (`src/data/`)

**Purpose**: Handle data loading, preprocessing, and management

**Components**:
- `data_loader.py`: Load MovieLens datasets (100K, 1M, 10M, 20M)
- `preprocessor.py`: Clean, filter, normalize, and split data

**Key Features**:
- Support for multiple dataset sizes
- Data cleaning and validation
- Sparse data filtering
- Train-test splitting with user stratification
- Negative sampling for implicit feedback

### 2. Model Layer (`src/models/`)

**Purpose**: Implement recommendation algorithms

**Components**:

#### Collaborative Filtering (`collaborative_filtering.py`)
- **Algorithms**: SVD, NMF, KNNBasic, KNNWithMeans
- **Library**: Surprise
- **Approach**: User-item interaction patterns
- **Best for**: Users with sufficient rating history

#### Content-Based Filtering (`content_based.py`)
- **Features**: Movie metadata (genres, titles)
- **Similarity**: TF-IDF + Cosine similarity
- **Approach**: Item feature matching
- **Best for**: Cold-start scenarios, explainable recommendations

#### Deep Learning (`deep_learning.py`)
- **Models**: Neural Collaborative Filtering (NCF), Autoencoder
- **Framework**: TensorFlow/Keras
- **Architecture**: Embedding layers + Dense layers
- **Best for**: Large-scale datasets, complex patterns

#### Hybrid Model (`hybrid.py`)
- **Approach**: Weighted combination of multiple models
- **Weights**: Configurable (default: CF=0.5, CB=0.3, DL=0.2)
- **Strategy**: Score aggregation and normalization
- **Best for**: Balanced recommendations leveraging multiple signals

### 3. Feature Engineering (`src/features/`)

**Purpose**: Extract and create features for models

**Features**:
- Temporal features (year, month, day, hour)
- User features (avg rating, rating std, activity level)
- Movie features (popularity, rating distribution)
- Interaction features (rating deviations)
- Genre features (one-hot encoding)

### 4. Evaluation Layer (`src/evaluation/`)

**Purpose**: Measure model performance

**Metrics**:

#### Rating Prediction
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)

#### Ranking Quality
- Precision@K
- Recall@K
- F1-Score@K
- NDCG@K (Normalized Discounted Cumulative Gain)

#### System Metrics
- Coverage (catalog coverage)
- Diversity (recommendation diversity)

### 5. API Layer (`src/api/`)

**Purpose**: Serve recommendations via REST API

**Framework**: Flask + Flask-CORS

**Endpoints**:
- `GET /api/recommendations/<user_id>` - Get personalized recommendations
- `GET /api/movies/<movie_id>` - Get movie details
- `GET /api/search?q=<query>` - Search movies
- `GET /api/similar/<movie_id>` - Get similar movies
- `POST /api/rate` - Submit rating
- `GET /api/stats` - Get dataset statistics

## Data Flow

```
1. Data Ingestion
   └─> Download MovieLens dataset
   └─> Load raw data (ratings, movies)

2. Preprocessing
   └─> Clean and validate
   └─> Filter sparse users/movies
   └─> Split train/test
   └─> Feature engineering

3. Model Training
   └─> Train collaborative filtering models
   └─> Train content-based model
   └─> Train deep learning model
   └─> Create hybrid ensemble

4. Evaluation
   └─> Rating prediction metrics
   └─> Ranking quality metrics
   └─> Cross-validation

5. Deployment
   └─> Load trained models
   └─> Start API server
   └─> Serve recommendations
```

## Design Decisions

### 1. Modular Architecture
- **Rationale**: Separation of concerns, easy testing, maintainability
- **Implementation**: Each component is independent and reusable

### 2. Multiple Recommendation Strategies
- **Rationale**: Different algorithms excel in different scenarios
- **Implementation**: Collaborative, content-based, deep learning, and hybrid

### 3. Hybrid Approach
- **Rationale**: Combine strengths of multiple models
- **Implementation**: Weighted ensemble with configurable weights

### 4. Surprise Library for CF
- **Rationale**: Well-tested, efficient implementations
- **Alternatives**: Custom implementations available if needed

### 5. TensorFlow for Deep Learning
- **Rationale**: Industry standard, good documentation
- **Alternatives**: PyTorch (commented in requirements.txt)

### 6. Flask for API
- **Rationale**: Lightweight, easy to deploy, Python-native
- **Alternatives**: FastAPI for production (better performance)

## Scalability Considerations

### Current Implementation
- **Dataset**: Up to 20M ratings
- **Models**: In-memory
- **API**: Single-threaded Flask

### Production Recommendations
1. **Database**: PostgreSQL or MongoDB for data storage
2. **Caching**: Redis for frequently accessed recommendations
3. **Model Serving**: TensorFlow Serving or TorchServe
4. **API**: FastAPI with async support
5. **Load Balancing**: Nginx or AWS ALB
6. **Monitoring**: Prometheus + Grafana
7. **Logging**: ELK stack or CloudWatch

## Configuration Management

**File**: `config/config.yaml`

**Sections**:
- Data settings (paths, dataset size)
- Model hyperparameters
- Evaluation metrics
- API configuration
- Logging settings

## Testing Strategy

**Unit Tests**: Test individual components
**Integration Tests**: Test component interactions
**End-to-End Tests**: Test complete workflows

**Framework**: pytest

## Future Enhancements

1. **Real-time Updates**: Streaming data processing
2. **A/B Testing**: Experiment framework
3. **Explainability**: LIME/SHAP for model interpretability
4. **Multi-modal**: Incorporate images, trailers
5. **Social Features**: Friend recommendations
6. **Cold-start Solutions**: Meta-learning approaches
7. **Contextual Recommendations**: Time, location, device
8. **Reinforcement Learning**: Bandit algorithms

## Dependencies

See `requirements.txt` for complete list.

**Core**:
- pandas, numpy: Data manipulation
- scikit-learn: ML utilities
- surprise: Collaborative filtering
- tensorflow: Deep learning
- flask: API server

## Development Workflow

1. Download data: `python scripts/download_data.py`
2. Preprocess: `python scripts/preprocess_data.py`
3. Train models: `python scripts/train_models.py`
4. Evaluate: `python scripts/evaluate_models.py`
5. Run API: `python src/api/app.py`

Or use Makefile:
```bash
make download
make preprocess
make train
make evaluate
make api
```
