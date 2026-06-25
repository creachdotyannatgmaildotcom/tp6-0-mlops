# tests/test_flow.py
"""Integration tests for flow"""
import pytest
from src.flows.transfer_learning import transfer_learning_pipeline


@pytest.mark.slow
def test_full_pipeline():
    """Test complete pipeline execution"""
    result = transfer_learning_pipeline()
    
    assert result is not None
    assert 'mlflow_run_id' in result
    assert 'inference_response' in result
    assert len(result['inference_response']) > 0