# src/tasks/model_loading.py
"""
Task: Load base LLM model
Best Practices 2025: Type hints, retry, caching
"""
from typing import Dict, Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prefect import task
from prefect.cache_policies import INPUTS

from src.config import settings


@task(
    name="Load Base Model",
    description="Load LLM model and tokenizer from Hugging Face",
    tags=["model", "loading", "huggingface"],
    retries=2,
    retry_delay_seconds=30,
    cache_policy=INPUTS,  # Cache based on model_name
    log_prints=True,
)
def load_base_model(model_name: str | None = None) -> Dict[str, Any]:
    """
    Load base model and tokenizer
    
    Args:
        model_name: Model identifier (default from settings)
    
    Returns:
        Dictionary with model, tokenizer, and metadata
    """
    model_name = model_name or settings.model_name

    print(f"Loading model: {model_name}")

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Handle missing pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("WARNING: Set pad_token = eos_token")

    # Metadata
    num_params = sum(p.numel() for p in model.parameters())

    print(f"Model loaded successfully")
    print(f"   Parameters: {num_params:,}")
    print(f"   Device: {model.device}")
    
    return {
        'model': model,
        'tokenizer': tokenizer,
        'model_name': model_name,
        'num_parameters': num_params,
    }