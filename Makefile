# Makefile for AI Movie Recommendation System

.PHONY: help install download preprocess train evaluate api test clean

help:
	@echo "Available commands:"
	@echo "  make install      - Install dependencies"
	@echo "  make download     - Download MovieLens dataset"
	@echo "  make preprocess   - Preprocess data"
	@echo "  make train        - Train all models"
	@echo "  make evaluate     - Evaluate models"
	@echo "  make api          - Run API server"
	@echo "  make test         - Run tests"
	@echo "  make clean        - Clean generated files"

install:
	pip install -r requirements.txt

download:
	python scripts/download_data.py --size 100k

preprocess:
	python scripts/preprocess_data.py --size 100k

train:
	python scripts/train_models.py --model all

evaluate:
	python scripts/evaluate_models.py

api:
	python src/api/app.py

test:
	pytest tests/ -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/
