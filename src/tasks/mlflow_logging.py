"""
MLflow Logging Task
Log model metadata and metrics to MLflow
"""
from typing import Dict, Any
import mlflow
from prefect import task, get_run_logger

from src.config import settings


@task(
    name="Log to MLflow",
    description="Log metadata, params and metrics to MLflow",
    retries=1,
    log_prints=True,
)
def log_to_mlflow(model_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Log experiment data to MLflow
    
    Args:
        model_data: Dict containing model info and metrics
    
    Returns:
        Dict with MLflow run info added
    """
    logger = get_run_logger()
    
    # Configure credentials
    settings.configure_environment()
    
    # Set tracking URI
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    logger.info(f"Logging to MLflow: {settings.mlflow_tracking_uri}")

    # Set experiment
    mlflow.set_experiment(settings.mlflow_experiment_name)

    # Use active run if exists, otherwise create new one
    active_run = mlflow.active_run()

    if active_run:
        # Use existing run (from training/evaluation tasks)
        logger.info(f"Using existing MLflow run: {active_run.info.run_id}")
        run_id = active_run.info.run_id
        
        # Log additional params/metrics to existing run
        mlflow.log_params({
            'model_name': model_data['model_name'],
            'total_params': model_data['total_params'],
            'trainable_params': model_data['trainable_params'],
            'lora_r': model_data['lora_config']['r'],
            'lora_alpha': model_data['lora_config']['alpha'],
            'lora_dropout': model_data['lora_config']['dropout'],
        })
        
        mlflow.log_metrics({
            'trainable_percent': model_data['trainable_percent'],
        })
        
        # Add tags
        mlflow.set_tags({
            'tp': 'tp7',
            'orchestrator': 'prefect',
            'model_family': 'smollm' if 'SmolLM' in model_data['model_name'] else 'qwen',
            'technique': 'lora',
            'training': 'completed',
        })

    else:
        # Create new run (fallback if no active run)
        logger.info("Creating new MLflow run")
        with mlflow.start_run(run_name="prefect-pipeline") as run:
            run_id = run.info.run_id
            
            # Log params
            mlflow.log_params({
                'model_name': model_data['model_name'],
                'total_params': model_data['total_params'],
                'trainable_params': model_data['trainable_params'],
                'lora_r': model_data['lora_config']['r'],
                'lora_alpha': model_data['lora_config']['alpha'],
                'lora_dropout': model_data['lora_config']['dropout'],
            })
            
            # Log metrics
            mlflow.log_metrics({
                'trainable_percent': model_data['trainable_percent'],
            })
            
            # Add tags
            mlflow.set_tags({
                'tp': 'tp7',
                'orchestrator': 'prefect',
                'model_family': 'smollm' if 'SmolLM' in model_data['model_name'] else 'qwen',
                'technique': 'lora',
            })

    logger.info(f"Logged to MLflow (Run ID: {run_id})")
    logger.info(f"   Trainable params: {model_data['trainable_percent']:.4f}%")

    logger.info(f"View run: http://localhost:5000/#/experiments/1/runs/{run_id}")
    logger.info(f"View experiment: http://localhost:5000/#/experiments/1")
    
    return {
        **model_data,
        'mlflow_run_id': run_id,
        'mlflow_experiment_name': settings.mlflow_experiment_name,
    }