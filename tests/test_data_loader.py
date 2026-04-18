"""
Unit tests for data loader
"""

import pytest
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader


class TestDataLoader:
    """Test DataLoader class"""
    
    def test_initialization(self):
        """Test DataLoader initialization"""
        loader = DataLoader("data/raw")
        assert loader.data_path == "data/raw"
        assert loader.ratings is None
        assert loader.movies is None
    
    def test_get_statistics_without_data(self):
        """Test get_statistics raises error without data"""
        loader = DataLoader("data/raw")
        
        with pytest.raises(ValueError):
            loader.get_statistics()
    
    # Add more tests as needed
