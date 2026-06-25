# tests/test_tasks.py
"""Unit tests for tasks"""
import pytest
from src.tasks.model_loading import load_base_model
from src.config import settings


def test_load_base_model():
    """Test model loading task"""
    result = load_base_model(model_name=settings.model_name)
    
    assert result is not None
    assert 'model' in result
    assert 'tokenizer' in result
    assert 'model_name' in result
    assert result['num_parameters'] > 0


def test_lora_config():
    """Test LoRA configuration"""
    from src.tasks.lora_adaptation import apply_lora
    
    # Mock data
    mock_data = load_base_model()
    
    result = apply_lora(mock_data, lora_r=4)
    
    assert 'lora_model' in result
    assert result['lora_config']['r'] == 4
    assert result['trainable_percent'] < 1.0