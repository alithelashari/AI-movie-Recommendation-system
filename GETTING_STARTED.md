# Getting Started - AI Movie Recommendation System

## Quick Start Guide

This guide will help you set up and run the AI Movie Recommendation System.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Git
- 2GB+ free disk space (for datasets)
- 4GB+ RAM recommended

## Installation Steps

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd AI_movie_recomendation_system
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or using the Makefile:
```bash
make install
```

## Running the Project

### Step 1: Download Dataset

Download the MovieLens 100K dataset:

```bash
python scripts/download_data.py --size 100k
```

This will download and extract the dataset to `data/raw/ml-100k/`

### Step 2: Preprocess Data

Clean and prepare the data for training:

```bash
python scripts/preprocess_data.py --size 100k
```

This creates:
- `data/processed/train_ratings.csv`
- `data/processed/test_ratings.csv`
- `data/processed/movies.csv`

### Step 3: Train Models

Train all recommendation models:

```bash
python scripts/train_models.py --model all
```

Or train specific models:
```bash
python scripts/train_models.py --model collaborative
python scripts/train_models.py --model content
python scripts/train_models.py --model deep
```

Trained models are saved to `models/saved_models/`

### Step 4: Evaluate Models

Evaluate model performance:

```bash
python scripts/evaluate_models.py
```

This will output:
- RMSE and MAE for rating prediction
- Precision@K, Recall@K, NDCG@K for ranking

### Step 5: Run API Server

Start the Flask API server:

```bash
python src/api/app.py
```

The API will be available at `http://localhost:5000`

## Using the API

### Get Recommendations

```bash
curl http://localhost:5000/api/recommendations/1?n=10&model=hybrid
```

Parameters:
- `n`: Number of recommendations (default: 10)
- `model`: Model type (collaborative, content_based, hybrid)

### Search Movies

```bash
curl "http://localhost:5000/api/search?q=Toy%20Story"
```

### Get Movie Details

```bash
curl http://localhost:5000/api/movies/1
```

### Get Similar Movies

```bash
curl http://localhost:5000/api/similar/1?n=10
```

### Submit Rating

```bash
curl -X POST http://localhost:5000/api/rate \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "movie_id": 100, "rating": 5}'
```

## Using Makefile (Recommended)

The project includes a Makefile for common tasks:

```bash
# Install dependencies
make install

# Download dataset
make download

# Preprocess data
make preprocess

# Train models
make train

# Evaluate models
make evaluate

# Run API server
make api

# Run tests
make test

# Clean generated files
make clean
```

## Project Structure

```
AI_movie_recomendation_system/
├── config/              # Configuration files
├── data/               # Data storage
│   ├── raw/           # Raw datasets
│   └── processed/     # Processed data
├── models/            # Saved models
│   ├── saved_models/  # Trained models
│   └── checkpoints/   # Training checkpoints
├── notebooks/         # Jupyter notebooks
├── scripts/           # Utility scripts
├── src/              # Source code
│   ├── api/          # API endpoints
│   ├── data/         # Data processing
│   ├── evaluation/   # Metrics
│   ├── features/     # Feature engineering
│   └── models/       # ML models
├── tests/            # Unit tests
└── results/          # Evaluation results
```

## Configuration

Edit `config/config.yaml` to customize:
- Dataset paths and sizes
- Model hyperparameters
- Evaluation metrics
- API settings
- Logging configuration

## Troubleshooting

### Issue: Module not found

**Solution**: Make sure you're in the virtual environment and have installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: Dataset not found

**Solution**: Run the download script:
```bash
python scripts/download_data.py --size 100k
```

### Issue: Out of memory during training

**Solution**: 
- Use a smaller dataset (100k instead of 1m)
- Reduce batch size in `config/config.yaml`
- Reduce model complexity (fewer layers, smaller embeddings)

### Issue: API returns 500 error

**Solution**: 
- Check that models are trained
- Check logs in `logs/app.log`
- Ensure data is preprocessed

## Next Steps

1. **Explore the Data**: Open `notebooks/exploratory_analysis.ipynb` in Jupyter
2. **Experiment with Models**: Modify hyperparameters in `config/config.yaml`
3. **Add Features**: Extend `src/features/feature_engineering.py`
4. **Improve API**: Add new endpoints in `src/api/app.py`
5. **Write Tests**: Add tests in `tests/`

## Development Workflow

1. Create a new branch for your feature
2. Make changes to the code
3. Run tests: `make test`
4. Commit changes with descriptive messages
5. Push to remote repository

## Resources

- **MovieLens Dataset**: https://grouplens.org/datasets/movielens/
- **Surprise Library**: https://surpriselib.com/
- **TensorFlow**: https://www.tensorflow.org/
- **Flask**: https://flask.palletsprojects.com/

## Getting Help

- Check `ARCHITECTURE.md` for system design details
- Review `README.md` for project overview
- Open an issue on GitHub for bugs
- Contact the course instructor for academic questions

## Academic Integrity

This is a semester project. Please:
- Do not copy code directly from other students
- Cite all external resources and libraries used
- Document your own contributions clearly
- Follow your institution's academic integrity policies

## License

This project is licensed under the MIT License - see LICENSE file for details.
