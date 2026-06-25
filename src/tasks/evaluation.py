# src/tasks/evaluation.py
"""Evaluation task - Compare before/after training"""
from typing import Dict, Any
import os
from prefect import task, get_run_logger
import mlflow

from src.config import settings


@task(
    name="Evaluate Model",
    description="Test modèle before/after training",
    log_prints=True,
)
def evaluate_model(model_data: Dict[str, Any]) -> Dict[str, Any]:
    """Test le modèle sur questions de training"""
    logger = get_run_logger()
    logger.info("Evaluating trained model...")

    # Set credentials from settings
    os.environ['AWS_ACCESS_KEY_ID'] = settings.aws_access_key_id
    os.environ['AWS_SECRET_ACCESS_KEY'] = settings.aws_secret_access_key
    os.environ['MLFLOW_S3_ENDPOINT_URL'] = settings.mlflow_s3_endpoint_url
    
    model = model_data['peft_model']
    tokenizer = model_data['tokenizer']
    
    test_questions = [
        "Qu'est-ce que le machine learning?",
        "Explique le deep learning",
        "C'est quoi le transfer learning?",
    ]
    
    responses = []
    
    for question in test_questions:
        prompt = f"Q: {question}\nA:"
        
        inputs = tokenizer(prompt, return_tensors="pt")
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        logger.info(f"\nQ: {question}")
        logger.info(f"A: {response.split('A:')[-1].strip()[:100]}...")
        
        responses.append({
            'question': question,
            'response': response
        })
    
    # Log to MLflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    
    # Log responses as artifact
    responses_text = "\n\n".join([
        f"Q: {r['question']}\nA: {r['response']}"
        for r in responses
    ])
    
    mlflow.log_text(responses_text, "evaluation_responses.txt")
    logger.info("Evaluation responses logged to MLflow")

    return {
        **model_data,
        'evaluation': responses
    }