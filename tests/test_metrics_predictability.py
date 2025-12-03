"""
Unit tests for predictability metrics (rpe, rqe, mie).
"""
import pytest
import pandas as pd
import numpy as np
from afmo.fc_metrics_predictability import rpe, rqe, mie


class TestRPEMetric:
    """Tests for Relative Percentage Error (RPE) metric."""
    
    def test_rpe_perfect_forecast(self):
        """RPE should be 0 for perfect forecasts."""
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])  # Perfect match
        y_past = pd.Series([1.0, 1.5, 2.0, 2.5])
        
        result = rpe(y_true, y_pred, y_past)
        assert result == 0.0, f"Perfect forecast should have RPE=0, got {result}"
    
    def test_rpe_all_zeros(self):
        """RPE should handle all-zero inputs gracefully."""
        y_true = pd.Series([0.0, 0.0, 0.0])
        y_pred = pd.Series([0.0, 0.0, 0.0])
        y_past = pd.Series([0.0, 0.0])
        
        result = rpe(y_true, y_pred, y_past)
        assert result == 0.0, f"All zeros should return 0, got {result}"
    
    def test_rpe_bounded_output(self):
        """RPE should always be in [0, 1]."""
        y_true = pd.Series([10.0, 20.0, 30.0])
        y_pred = pd.Series([15.0, 25.0, 35.0])  # Some error
        y_past = pd.Series([10.0, 12.0, 14.0, 16.0])
        
        result = rpe(y_true, y_pred, y_past)
        assert 0.0 <= result <= 1.0, f"RPE should be in [0,1], got {result}"
    
    def test_rpe_length_mismatch(self):
        """RPE should handle length mismatches."""
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = pd.Series([1.1, 2.1, 2.9])  # Shorter than y_true
        y_past = pd.Series([1.0, 1.5, 2.0])
        
        result = rpe(y_true, y_pred, y_past)
        assert result is not None
        assert 0.0 <= result <= 1.0


class TestRQEMetric:
    """Tests for Relative Quantity Error (RQE) metric."""
    
    def test_rqe_perfect_total(self):
        """RQE should be 0 when totals match exactly."""
        y_true = pd.Series([1.0, 2.0, 3.0])  # sum = 6
        y_pred = pd.Series([0.5, 2.5, 3.0])  # sum = 6
        y_past = pd.Series([1.0, 2.0, 3.0])
        
        result = rqe(y_true, y_pred, y_past)
        assert result == 0.0, f"Matching totals should have RQE=0, got {result}"
    
    def test_rqe_bounded_output(self):
        """RQE should always be in [0, 1]."""
        y_true = pd.Series([10.0, 20.0, 30.0])
        y_pred = pd.Series([15.0, 25.0, 40.0])
        y_past = pd.Series([10.0, 12.0, 14.0])
        
        result = rqe(y_true, y_pred, y_past)
        assert 0.0 <= result <= 1.0, f"RQE should be in [0,1], got {result}"


class TestMIEMetric:
    """Tests for Mean Interval Error (MIE) metric."""
    
    def test_mie_perfect_coverage(self):
        """MIE should be 0 when all points are inside intervals."""
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y_low = pd.Series([0.5, 1.5, 2.5, 3.5, 4.5])
        y_high = pd.Series([1.5, 2.5, 3.5, 4.5, 5.5])
        
        result = mie(y_true, y_low, y_high)
        assert result == 0.0, f"Perfect coverage should have MIE=0, got {result}"
    
    def test_mie_all_miss(self):
        """MIE should be 1 when all points are outside intervals."""
        y_true = pd.Series([10.0, 20.0, 30.0])
        y_low = pd.Series([0.0, 0.0, 0.0])
        y_high = pd.Series([1.0, 1.0, 1.0])
        
        result = mie(y_true, y_low, y_high)
        assert result == 1.0, f"All misses should have MIE=1, got {result}"
    
    def test_mie_partial_coverage(self):
        """MIE should correctly compute partial coverage."""
        y_true = pd.Series([1.0, 2.0, 10.0, 4.0])  # One outlier
        y_low = pd.Series([0.5, 1.5, 2.5, 3.5])
        y_high = pd.Series([1.5, 2.5, 3.5, 4.5])
        
        result = mie(y_true, y_low, y_high)
        assert result == 0.25, f"1 miss out of 4 should be 0.25, got {result}"
    
    def test_mie_length_mismatch(self):
        """MIE should handle arrays of different lengths."""
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y_low = pd.Series([0.5, 1.5, 2.5])  # Shorter
        y_high = pd.Series([1.5, 2.5, 3.5])  # Shorter
        
        result = mie(y_true, y_low, y_high)
        assert result is not None
        assert 0.0 <= result <= 1.0
    
    def test_mie_flipped_intervals(self):
        """MIE should handle and correct flipped intervals (low > high)."""
        y_true = pd.Series([2.0, 3.0])
        y_low = pd.Series([3.0, 4.0])  # Accidentally higher than y_high
        y_high = pd.Series([1.0, 2.0])  # Accidentally lower than y_low
        
        result = mie(y_true, y_low, y_high)
        # After swapping, intervals should be [1,3] and [2,4]
        # y_true values 2.0 and 3.0 should both be inside
        assert result == 0.0, f"After swapping, coverage should be perfect, got {result}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
