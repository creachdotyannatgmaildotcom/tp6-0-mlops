# src/flows/training_pipeline.py
"""
TP7 - Training Pipeline avec vrai training
"""
from typing import Dict, Any
import time
from prefect import flow, get_run_logger

from src.tasks.model_loading import load_base_model
from src.tasks.lora_adaptation import apply_lora
from src.tasks.training import train_lora_adapter  # 🆕
from src.tasks.evaluation import evaluate_model     # 🆕
from src.tasks.mlflow_logging import log_to_mlflow
from src.tasks.inference import test_inference


@flow(
    name="Training Pipeline TP7",
    description="Pipeline complet avec vrai training (30s demo)",
    version="3.0.0",
    log_prints=True,
)
def training_pipeline(
    model_name: str | None = None,
    lora_r: int | None = None,
    test_prompt: str | None = None,
) -> Dict[str, Any]:
    """
    Pipeline complet avec training réel
    
    Steps:
    1. Load model
    2. Apply LoRA config
    3. 🆕 TRAIN adapter (30s)
    4. 🆕 Evaluate before/after
    5. Log to MLflow
    6. Test inference
    """
    logger = get_run_logger()
    
    logger.info("=" * 70)
    logger.info("🚀 TP7 - Training Pipeline")
    logger.info("=" * 70)
    
    start_time = time.time()
    
    # Task 1: Load model
    logger.info("\n📥 Task 1/6: Loading base model...")
    model_data = load_base_model(model_name=model_name)
    
    # Task 2: Apply LoRA
    logger.info("\n🔧 Task 2/6: Applying LoRA configuration...")
    lora_data = apply_lora(model_data, lora_r=lora_r)
    
    # Task 3: 🆕 TRAIN !
    logger.info("\n🔥 Task 3/6: TRAINING LoRA adapter...")
    trained_data = train_lora_adapter(lora_data)
    
    # Task 4: 🆕 Evaluate
    logger.info("\n🧪 Task 4/6: Evaluating trained model...")
    evaluated_data = evaluate_model(trained_data)
    
    # Task 5: Log to MLflow
    logger.info("\n📊 Task 5/6: Logging to MLflow...")
    mlflow_data = log_to_mlflow(evaluated_data)
    
    # Task 6: Test inference
    logger.info("\n🧪 Task 6/6: Testing inference...")
    final_data = test_inference(mlflow_data, prompt=test_prompt)
    
    # Summary
    total_duration = time.time() - start_time
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ Training Pipeline Completed!")
    logger.info("=" * 70)
    logger.info(f"⏱️  Total Duration: {total_duration:.1f}s")
    logger.info(f"🔥 Training Loss: {trained_data['training_metrics']['loss']:.4f}")
    logger.info(f"⚡ Training Time: {trained_data['training_metrics']['duration']:.1f}s")
    logger.info("=" * 70)
    
    return {
        **final_data,
        'pipeline_duration': total_duration,
    }


if __name__ == "__main__":
    result = training_pipeline()
    print("\n✅ Pipeline completed!")