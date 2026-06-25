"""
Inference Task
Test the fine-tuned model with sample prompts
"""
from typing import Dict, Any

from prefect import task, get_run_logger
import mlflow

from src.config import settings


@task(
    name="Test Inference",
    description="Run inference with the fine-tuned model",
    log_prints=True,
)
def test_inference(
    pipeline_data: Dict[str, Any],
    prompt: str | None = None,
) -> Dict[str, Any]:
    """
    Test inference on sample prompt
    
    Args:
        pipeline_data: Dict containing model and tokenizer
        prompt: Optional custom prompt
    
    Returns:
        Dict with inference results
    """
    logger = get_run_logger()
    logger.info("Testing inference with LoRA model...")

    # Configure credentials
    settings.configure_environment()

    # Use 'peft_model' not 'lora_model'
    model = pipeline_data['peft_model']
    tokenizer = pipeline_data['tokenizer']

    # Default test prompt
    if prompt is None:
        prompt = "Qu'est-ce que le Transfer Learning en intelligence artificielle ?"

    logger.info(f"Prompt: {prompt}")

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate
    logger.info("Generating response...")
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    logger.info("Inference completed")
    logger.info(f"   Response length: {len(response)} characters")
    logger.info(f"   First 100 chars: {response[:100]}...")

    # Log to MLflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    try:
        mlflow.log_text(response, "inference_sample.txt")
        logger.info("Inference sample logged to MLflow")
    except Exception as e:
        logger.warning(f"WARNING: Could not log inference to MLflow: {e}")
    
    return {
        **pipeline_data,
        'inference': {
            'prompt': prompt,
            'response': response,
            'response_length': len(response),
        }
    }
