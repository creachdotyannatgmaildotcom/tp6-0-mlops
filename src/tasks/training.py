# src/tasks/training.py
"""
Training task - Ultra-rapide pour demo
"""
from typing import Dict, Any
import time
from prefect import task, get_run_logger
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
import mlflow

from src.data.mini_dataset import get_mini_training_dataset, format_instruction
from src.config import settings


@task(
    name="Train LoRA Adapter",
    description="Training ultra-rapide sur mini dataset",
    retries=1,
    log_prints=True,
)
def train_lora_adapter(model_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Training ultra-rapide (30 secondes)
    
    Args:
        model_data: Dict avec model, tokenizer
    
    Returns:
        Dict avec model entraîné + metrics
    """
    logger = get_run_logger()
        # Set credentials from settings
    import os
    os.environ['AWS_ACCESS_KEY_ID'] = settings.aws_access_key_id
    os.environ['AWS_SECRET_ACCESS_KEY'] = settings.aws_secret_access_key
    os.environ['MLFLOW_S3_ENDPOINT_URL'] = settings.mlflow_s3_endpoint_url
    logger.info("Starting REAL training...")

    start_time = time.time()

    # Get model & tokenizer
    model = model_data['peft_model']
    tokenizer = model_data['tokenizer']

    # 1. Load mini dataset (10 exemples)
    logger.info("Loading mini dataset (10 samples)...")
    dataset = get_mini_training_dataset()
    
    # 2. Format dataset
    formatted_dataset = dataset.map(
        format_instruction,
        remove_columns=dataset.column_names
    )
    
    # 3. Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )
    
    tokenized_dataset = formatted_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )
    
    logger.info(f"   Dataset size: {len(tokenized_dataset)} samples")
    
    # 4. Training arguments (ULTRA RAPIDE)
    training_args = TrainingArguments(
        output_dir="./training_output",
        num_train_epochs=1,           # 1 epoch seulement
        per_device_train_batch_size=2, # Batch size mini
        learning_rate=2e-4,
        warmup_steps=2,               # Presque pas de warmup
        logging_steps=1,              # Log chaque step
        save_steps=100,               # Pas de save intermédiaire
        save_total_limit=1,
        report_to="none",             # Pas de wandb/tensorboard
        max_steps=5,                  # SEULEMENT 5 STEPS
    )

    logger.info("Training config:")
    logger.info(f"   Epochs: {training_args.num_train_epochs}")
    logger.info(f"   Max steps: {training_args.max_steps}")
    logger.info(f"   Batch size: {training_args.per_device_train_batch_size}")
    logger.info(f"   Learning rate: {training_args.learning_rate}")
    
    # 5. Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, pas masked LM
    )
    
    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # 7. TRAINING!
    logger.info("Starting training loop...")
    train_result = trainer.train()

    training_duration = time.time() - start_time

    # 8. Extract metrics
    final_loss = train_result.training_loss

    logger.info("Training completed!")
    logger.info(f"   Duration: {training_duration:.1f}s")
    logger.info(f"   Final loss: {final_loss:.4f}")
    
    # 9. Log to MLflow (current run)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    
    # Log training metrics
    mlflow.log_metrics({
        'training_loss': final_loss,
        'training_duration_s': training_duration,
        'num_train_samples': len(tokenized_dataset),
        'num_train_epochs': training_args.num_train_epochs,
        'learning_rate': training_args.learning_rate,
    })
    
    # Log training history (loss par step)
    for i, log in enumerate(trainer.state.log_history):
        if 'loss' in log:
            mlflow.log_metric(f'step_{i}_loss', log['loss'], step=i)
    
    return {
        **model_data,
        'training_metrics': {
            'loss': final_loss,
            'duration': training_duration,
            'num_samples': len(tokenized_dataset),
        }
    }