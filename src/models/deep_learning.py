"""
Deep Learning Models for Recommendation
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Tuple, List
import logging

logger = logging.getLogger(__name__)


class NeuralCollaborativeFiltering(Model):
    """Neural Collaborative Filtering (NCF) model"""
    
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 50,
        hidden_layers: List[int] = [128, 64, 32],
        dropout_rate: float = 0.2
    ):
        """
        Initialize NCF model
        
        Args:
            num_users: Number of unique users
            num_movies: Number of unique movies
            embedding_dim: Dimension of embeddings
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate
        """
        super(NeuralCollaborativeFiltering, self).__init__()
        
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_dim = embedding_dim
        
        # User and movie embeddings
        self.user_embedding = layers.Embedding(
            num_users + 1,
            embedding_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(1e-6),
            name="user_embedding"
        )
        
        self.movie_embedding = layers.Embedding(
            num_movies + 1,
            embedding_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(1e-6),
            name="movie_embedding"
        )
        
        # Hidden layers
        self.hidden = []
        for units in hidden_layers:
            self.hidden.append(layers.Dense(units, activation="relu"))
            self.hidden.append(layers.Dropout(dropout_rate))
        
        # Output layer
        self.output_layer = layers.Dense(1, activation="sigmoid")
    
    def call(self, inputs, training=False):
        """Forward pass"""
        user_ids, movie_ids = inputs
        
        # Get embeddings
        user_vec = self.user_embedding(user_ids)
        movie_vec = self.movie_embedding(movie_ids)
        
        # Concatenate embeddings
        concat = layers.Concatenate()([user_vec, movie_vec])
        
        # Pass through hidden layers
        x = concat
        for layer in self.hidden:
            x = layer(x, training=training)
        
        # Output
        output = self.output_layer(x)
        
        return output


class AutoEncoderRecommender(Model):
    """Autoencoder-based recommendation model"""
    
    def __init__(
        self,
        input_dim: int,
        encoding_dims: List[int] = [512, 256, 128],
        dropout_rate: float = 0.2
    ):
        """
        Initialize Autoencoder
        
        Args:
            input_dim: Input dimension (number of movies)
            encoding_dims: Dimensions of encoding layers
            dropout_rate: Dropout rate
        """
        super(AutoEncoderRecommender, self).__init__()
        
        self.input_dim = input_dim
        
        # Encoder
        self.encoder_layers = []
        for dim in encoding_dims:
            self.encoder_layers.append(layers.Dense(dim, activation="relu"))
            self.encoder_layers.append(layers.Dropout(dropout_rate))
        
        # Decoder
        self.decoder_layers = []
        for dim in reversed(encoding_dims[:-1]):
            self.decoder_layers.append(layers.Dense(dim, activation="relu"))
            self.decoder_layers.append(layers.Dropout(dropout_rate))
        
        # Output layer
        self.output_layer = layers.Dense(input_dim, activation="sigmoid")
    
    def call(self, inputs, training=False):
        """Forward pass"""
        # Encoder
        x = inputs
        for layer in self.encoder_layers:
            x = layer(x, training=training)
        
        # Decoder
        for layer in self.decoder_layers:
            x = layer(x, training=training)
        
        # Output
        output = self.output_layer(x)
        
        return output


class DeepLearningRecommender:
    """Wrapper class for deep learning recommendation models"""
    
    def __init__(
        self,
        model_type: str = "NCF",
        embedding_dim: int = 50,
        hidden_layers: List[int] = [128, 64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize deep learning recommender
        
        Args:
            model_type: Type of model (NCF, AutoEncoder)
            embedding_dim: Embedding dimension
            hidden_layers: Hidden layer sizes
            dropout_rate: Dropout rate
            learning_rate: Learning rate
        """
        self.model_type = model_type
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        self.user_encoder = None
        self.movie_encoder = None
        self.is_trained = False
    
    def _prepare_data(
        self,
        ratings: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prepare data for training"""
        # Encode user and movie IDs
        from sklearn.preprocessing import LabelEncoder
        
        self.user_encoder = LabelEncoder()
        self.movie_encoder = LabelEncoder()
        
        user_ids = self.user_encoder.fit_transform(ratings["user_id"])
        movie_ids = self.movie_encoder.fit_transform(ratings["movie_id"])
        
        # Normalize ratings to [0, 1]
        ratings_normalized = (ratings["rating"] - ratings["rating"].min()) / (
            ratings["rating"].max() - ratings["rating"].min()
        )
        
        return user_ids, movie_ids, ratings_normalized.values
    
    def build_model(self, num_users: int, num_movies: int):
        """Build the model"""
        if self.model_type == "NCF":
            self.model = NeuralCollaborativeFiltering(
                num_users=num_users,
                num_movies=num_movies,
                embedding_dim=self.embedding_dim,
                hidden_layers=self.hidden_layers,
                dropout_rate=self.dropout_rate
            )
        elif self.model_type == "AutoEncoder":
            self.model = AutoEncoderRecommender(
                input_dim=num_movies,
                encoding_dims=self.hidden_layers,
                dropout_rate=self.dropout_rate
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["mae", "mse"]
        )
    
    def train(
        self,
        ratings: pd.DataFrame,
        epochs: int = 50,
        batch_size: int = 256,
        validation_split: float = 0.1
    ):
        """
        Train the model
        
        Args:
            ratings: Training ratings DataFrame
            epochs: Number of epochs
            batch_size: Batch size
            validation_split: Validation split ratio
        """
        logger.info(f"Training {self.model_type} model...")
        
        # Prepare data
        user_ids, movie_ids, ratings_values = self._prepare_data(ratings)
        
        # Build model
        num_users = len(self.user_encoder.classes_)
        num_movies = len(self.movie_encoder.classes_)
        self.build_model(num_users, num_movies)
        
        # Train
        if self.model_type == "NCF":
            history = self.model.fit(
                [user_ids, movie_ids],
                ratings_values,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=5,
                        restore_best_weights=True
                    )
                ],
                verbose=1
            )
        else:
            # For AutoEncoder, create user-item matrix
            # This is a simplified version
            logger.warning("AutoEncoder training not fully implemented")
            history = None
        
        self.is_trained = True
        logger.info("Training completed")
        
        return history
    
    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating for user-movie pair
        
        Args:
            user_id: User ID
            movie_id: Movie ID
            
        Returns:
            Predicted rating
        """
        if not self.is_trained:
            raise ValueError("Model not trained")
        
        try:
            user_encoded = self.user_encoder.transform([user_id])[0]
            movie_encoded = self.movie_encoder.transform([movie_id])[0]
            
            prediction = self.model.predict(
                [np.array([user_encoded]), np.array([movie_encoded])],
                verbose=0
            )
            
            return float(prediction[0][0])
        except ValueError:
            # User or movie not in training set
            return 0.5
    
    def recommend(
        self,
        user_id: int,
        all_movie_ids: List[int],
        rated_movies: List[int],
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Get recommendations for a user
        
        Args:
            user_id: User ID
            all_movie_ids: All available movie IDs
            rated_movies: Movies already rated by user
            n: Number of recommendations
            
        Returns:
            List of (movie_id, score) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained")
        
        # Get unrated movies
        unrated_movies = [m for m in all_movie_ids if m not in rated_movies]
        
        # Predict ratings
        predictions = []
        for movie_id in unrated_movies:
            score = self.predict(user_id, movie_id)
            predictions.append((movie_id, score))
        
        # Sort and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]
    
    def save(self, filepath: str):
        """Save model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model"""
        self.model = keras.models.load_model(filepath)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
