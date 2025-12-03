"""
Integration test for meta_trainer using small real dataset.
"""
import pytest
import pandas as pd
import numpy as np
import os
import tempfile


@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""
    dates = pd.date_range(start="2023-01-01", periods=100, freq="D")
    data = pd.DataFrame({
        "ts1": np.sin(np.linspace(0, 4*np.pi, 100)) + np.random.normal(0, 0.1, 100),
        "ts2": np.cos(np.linspace(0, 4*np.pi, 100)) + np.random.normal(0, 0.1, 100),
        "ts3": np.random.normal(5, 1, 100),
    }, index=dates)
    return data


class TestMetaTrainerBasic:
    """Basic tests for meta_trainer.train_and_save_meta_model."""
    
    def test_train_saves_model_file(self, sample_data):
        """Test that training creates a model file."""
        from afmo.meta_trainer import train_and_save_meta_model
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "test_model.pkl")
            
            results = train_and_save_meta_model(
                data=sample_data,
                target_model_family="LightGBM",
                target_output_name="test",
                horizon=5,
                ground_truth_mode="fast",
                n_windows=2,  # Small for fast testing
                model_path=model_path
            )
            
            assert os.path.exists(model_path), "Model file should be created"
            assert 'model_path' in results
            assert results['model_path'] == model_path
    
    def test_train_returns_results(self, sample_data):
        """Test that training returns result dictionary with expected keys."""
        from afmo.meta_trainer import train_and_save_meta_model
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "test_model.pkl")
            
            results = train_and_save_meta_model(
                data=sample_data,
                target_model_family="LightGBM",
                target_output_name="test",
                horizon=5,
                ground_truth_mode="fast",
                n_windows=2,
                model_path=model_path
            )
            
            assert isinstance(results, dict)
            assert 'model_path' in results
            assert 'horizon' in results
            assert 'trained_on_model' in results
    
    def test_train_handles_insufficient_data(self):
        """Test that training handles series with insufficient data gracefully."""
        from afmo.meta_trainer import train_and_save_meta_model
        
        # Create very short series (too short for meaningful windows)
        short_data = pd.DataFrame({
            "ts1": [1.0, 2.0, 3.0, 4.0, 5.0]
        })
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "test_model.pkl")
            
            results = train_and_save_meta_model(
                data=short_data,
                target_model_family="LightGBM",
                target_output_name="test",
                horizon=12,  # Longer than series!
                ground_truth_mode="fast",
                n_windows=2,
                model_path=model_path
            )
            
            # Should handle gracefully (might return error or skip series)
            assert isinstance(results, dict)


class TestMetaModelLoading:
    """Tests for loading and using trained meta-models."""
    
    def test_model_bundle_structure(self, sample_data):
        """Test that saved model has expected structure."""
        from afmo.meta_trainer import train_and_save_meta_model
        import pickle
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "test_model.pkl")
            
            train_and_save_meta_model(
                data=sample_data,
                target_model_family="LightGBM",
                target_output_name="test",
                horizon=5,
                ground_truth_mode="fast",
                n_windows=2,
                model_path=model_path
            )
            
            # Load and check structure
            with open(model_path, "rb") as f:
                bundle = pickle.load(f)
            
            assert isinstance(bundle, dict)
            assert '__meta__' in bundle
            
            meta = bundle['__meta__']
            assert 'feature_names' in meta
            assert 'trained_on_model' in meta
            assert 'horizon' in meta
            assert isinstance(meta['feature_names'], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
