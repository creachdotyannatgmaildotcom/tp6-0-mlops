# src/flows/transfer_learning.py
"""
Transfer Learning Pipeline with Prefect
Best Practices 2025: Async, error handling, observability
"""
from typing import Dict, Any
from prefect import flow
from prefect.logging import get_run_logger

from src.config import settings
from src.tasks.model_loading import load_base_model
from src.tasks.lora_adaptation import apply_lora
from src.tasks.mlflow_logging import log_to_mlflow
from src.tasks.inference import test_inference


@flow(
    name="Transfer Learning Pipeline",
    description="End-to-end LLM transfer learning with LoRA",
    version="1.0.0",
    # flow_run_name="transfer-learning-{date:%Y%m%d-%H%M%S}",
    log_prints=True,
    persist_result=True,
)
def transfer_learning_pipeline(
    model_name: str | None = None,
    lora_r: int | None = None,
    test_prompt: str | None = None,
) -> Dict[str, Any]:
    """
    Main pipeline orchestrating transfer learning
    
    Args:
        model_name: Override model from settings
        lora_r: Override LoRA rank from settings
        test_prompt: Custom test prompt
    
    Returns:
        Complete pipeline results
    """
    logger = get_run_logger()

    logger.info("Starting Transfer Learning Pipeline")
    logger.info(f"   Model: {model_name or settings.model_name}")
    logger.info(f"   LoRA r: {lora_r or settings.lora_r}")

    try:
        # Task 1: Load base model
        logger.info("Task 1/4: Loading base model...")
        model_data = load_base_model(model_name=model_name)

        # Task 2: Apply LoRA
        logger.info("Task 2/4: Applying LoRA adapters...")
        lora_data = apply_lora(model_data, lora_r=lora_r)

        # Task 3: Log to MLflow
        logger.info("Task 3/4: Logging to MLflow...")
        mlflow_data = log_to_mlflow(lora_data)

        # Task 4: Test inference
        logger.info("Task 4/4: Testing inference...")
        final_data = test_inference(mlflow_data, prompt=test_prompt)

        logger.info("Pipeline completed successfully!")
        logger.info(f"   MLflow Run: {final_data['mlflow_run_id']}")
        logger.info(f"   Trainable params: {final_data['trainable_percent']:.4f}%")

        return final_data

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


# Entry point for direct execution
if __name__ == "__main__":
    result = transfer_learning_pipeline()
    print(f"\n{'='*60}")
    print(f"Pipeline Result:")
    print(f"  MLflow Run: {result['mlflow_run_id']}")
    print(f"  Model: {result['model_name']}")
    print(f"  Trainable: {result['trainable_percent']:.4f}%")
    print(f"{'='*60}")