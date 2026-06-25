"""
LoRA Adaptation Task
Apply LoRA configuration to base model
"""
from typing import Dict, Any

from prefect import task, get_run_logger
from peft import LoraConfig, get_peft_model

from src.config import settings


@task(
    name="Apply LoRA",
    description="Configure LoRA adapter layers",
    retries=2,
    log_prints=True,
)
def apply_lora(
    model_data: Dict[str, Any],
    lora_r: int | None = None,
) -> Dict[str, Any]:
    """
    Apply LoRA configuration to model
    
    Args:
        model_data: Dict containing model and tokenizer
        lora_r: LoRA rank (default from config)
    
    Returns:
        Dict with peft_model and metadata
    """
    logger = get_run_logger()
    
    # Get config
    r = lora_r if lora_r is not None else settings.lora_r
    
    logger.info(f"Configuring LoRA adapter (r={r})...")
    
    # LoRA configuration
    peft_config = LoraConfig(
        r=r,
        lora_alpha=settings.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=settings.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA to model
    base_model = model_data['model']
    peft_model = get_peft_model(base_model, peft_config)
    
    # Calculate trainable params
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_percent = 100 * trainable_params / total_params

    logger.info(f"LoRA adapter configured")
    logger.info(f"   Total params: {total_params:,}")
    logger.info(f"   Trainable params: {trainable_params:,}")
    logger.info(f"   Trainable: {trainable_percent:.4f}%")

    return {
        'model': base_model,                    # Keep base model
        'peft_model': peft_model,              # Add peft_model key
        'tokenizer': model_data['tokenizer'],
        'model_name': model_data['model_name'],
        'total_params': total_params,
        'trainable_params': trainable_params,
        'trainable_percent': trainable_percent,
        'lora_config': {
            'r': r,
            'alpha': settings.lora_alpha,
            'dropout': settings.lora_dropout,
        }
    }
