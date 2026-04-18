"""
Flask API for Movie Recommendation System
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import logging
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import DataLoader
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from models.hybrid import HybridRecommender

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for models and data
models = {}
data = {}


def load_models_and_data():
    """Load trained models and data"""
    global models, data
    
    logger.info("Loading data and models...")
    
    try:
        # Load data
        data_loader = DataLoader("data/processed")
        ratings, movies = data_loader.load_movielens("100k")
        
        data["ratings"] = ratings
        data["movies"] = movies
        data["loader"] = data_loader
        
        # Load or train models (simplified - in production, load pre-trained models)
        logger.info("Initializing models...")
        
        # Collaborative filtering
        cf_model = CollaborativeFilteringModel(algorithm="SVD")
        cf_model.train(ratings)
        models["collaborative"] = cf_model
        
        # Content-based
        cb_model = ContentBasedModel()
        cb_model.train(movies)
        models["content_based"] = cb_model
        
        # Hybrid
        hybrid_model = HybridRecommender(
            collaborative_model=cf_model,
            content_based_model=cb_model
        )
        models["hybrid"] = hybrid_model
        
        logger.info("Models loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        # Use dummy data for development
        data["ratings"] = pd.DataFrame()
        data["movies"] = pd.DataFrame()


@app.route("/")
def home():
    """Home endpoint"""
    return jsonify({
        "message": "AI Movie Recommendation System API",
        "version": "1.0.0",
        "endpoints": {
            "recommendations": "/api/recommendations/<user_id>",
            "movie": "/api/movies/<movie_id>",
            "search": "/api/search?q=<query>",
            "rate": "/api/rate (POST)",
            "similar": "/api/similar/<movie_id>"
        }
    })


@app.route("/api/recommendations/<int:user_id>", methods=["GET"])
def get_recommendations(user_id):
    """
    Get movie recommendations for a user
    
    Query parameters:
        - n: Number of recommendations (default: 10)
        - model: Model to use (collaborative, content_based, hybrid)
    """
    try:
        n = int(request.args.get("n", 10))
        model_type = request.args.get("model", "hybrid")
        
        # Get user's rated movies
        user_ratings = data["ratings"][data["ratings"]["user_id"] == user_id]
        rated_movies = user_ratings["movie_id"].tolist()
        
        if len(rated_movies) == 0:
            return jsonify({
                "error": "User not found or has no ratings"
            }), 404
        
        # Get recommendations based on model type
        if model_type == "collaborative":
            recommendations = models["collaborative"].recommend(
                user_id, data["movies"], rated_movies, n
            )
        elif model_type == "content_based":
            recommendations = models["content_based"].recommend(
                user_ratings, n
            )
        elif model_type == "hybrid":
            recommendations = models["hybrid"].recommend(
                user_id, user_ratings, data["movies"], rated_movies, n
            )
        else:
            return jsonify({"error": "Invalid model type"}), 400
        
        # Format response
        result = []
        for movie_id, score in recommendations:
            movie_info = data["movies"][data["movies"]["movie_id"] == movie_id]
            if not movie_info.empty:
                result.append({
                    "movie_id": int(movie_id),
                    "title": movie_info.iloc[0]["title"],
                    "score": float(score)
                })
        
        return jsonify({
            "user_id": user_id,
            "model": model_type,
            "recommendations": result
        })
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/movies/<int:movie_id>", methods=["GET"])
def get_movie(movie_id):
    """Get movie details"""
    try:
        movie = data["movies"][data["movies"]["movie_id"] == movie_id]
        
        if movie.empty:
            return jsonify({"error": "Movie not found"}), 404
        
        movie_dict = movie.iloc[0].to_dict()
        
        # Get average rating
        movie_ratings = data["ratings"][data["ratings"]["movie_id"] == movie_id]
        if not movie_ratings.empty:
            movie_dict["avg_rating"] = float(movie_ratings["rating"].mean())
            movie_dict["num_ratings"] = int(len(movie_ratings))
        
        return jsonify(movie_dict)
        
    except Exception as e:
        logger.error(f"Error fetching movie: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/search", methods=["GET"])
def search_movies():
    """Search for movies by title"""
    try:
        query = request.args.get("q", "")
        limit = int(request.args.get("limit", 20))
        
        if not query:
            return jsonify({"error": "Query parameter 'q' is required"}), 400
        
        # Search in titles
        results = data["movies"][
            data["movies"]["title"].str.contains(query, case=False, na=False)
        ].head(limit)
        
        movies_list = results.to_dict("records")
        
        return jsonify({
            "query": query,
            "count": len(movies_list),
            "results": movies_list
        })
        
    except Exception as e:
        logger.error(f"Error searching movies: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/similar/<int:movie_id>", methods=["GET"])
def get_similar_movies(movie_id):
    """Get similar movies based on content"""
    try:
        n = int(request.args.get("n", 10))
        
        similar_movies = models["content_based"].get_similar_movies(movie_id, n)
        
        result = []
        for sim_movie_id, score in similar_movies:
            movie_info = data["movies"][data["movies"]["movie_id"] == sim_movie_id]
            if not movie_info.empty:
                result.append({
                    "movie_id": int(sim_movie_id),
                    "title": movie_info.iloc[0]["title"],
                    "similarity": float(score)
                })
        
        return jsonify({
            "movie_id": movie_id,
            "similar_movies": result
        })
        
    except Exception as e:
        logger.error(f"Error finding similar movies: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/rate", methods=["POST"])
def rate_movie():
    """Submit a movie rating"""
    try:
        data_json = request.get_json()
        
        required_fields = ["user_id", "movie_id", "rating"]
        if not all(field in data_json for field in required_fields):
            return jsonify({
                "error": f"Missing required fields: {required_fields}"
            }), 400
        
        # In a real system, this would update the database
        # For now, just return success
        return jsonify({
            "message": "Rating submitted successfully",
            "user_id": data_json["user_id"],
            "movie_id": data_json["movie_id"],
            "rating": data_json["rating"]
        })
        
    except Exception as e:
        logger.error(f"Error submitting rating: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def get_statistics():
    """Get dataset statistics"""
    try:
        stats = data["loader"].get_statistics()
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Load models and data on startup
    load_models_and_data()
    
    # Run app
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
