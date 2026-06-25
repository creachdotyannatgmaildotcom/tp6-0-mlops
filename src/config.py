"""
Configuration management using Pydantic Settings
"""
import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env"""
    
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        case_sensitive=False,
    )
    
    # MLflow
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_s3_endpoint_url: str = Field(default="http://localhost:9000")
    mlflow_experiment_name: str = Field(default="transfer-learning-llm-tp3")
    
    # MinIO / AWS Credentials (pour compatibilité S3)
    aws_access_key_id: str = Field(default="minioadmin")
    aws_secret_access_key: str = Field(default="minioadmin")
    
    # Prefect
    prefect_api_url: str = Field(default="http://localhost:4200/api")
    prefect_logging_level: str = Field(default="INFO")
    
    # Model Config
    model_name: str = Field(default="HuggingFaceTB/SmolLM2-360M-Instruct")
    model_output_dir: str = Field(default="./models/smol-lora")
    
    # LoRA Config
    lora_r: int = Field(default=8, ge=1, le=128)
    lora_alpha: int = Field(default=16)
    lora_dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    
    def configure_environment(self):
        """Configure AWS/MinIO credentials in environment for boto3"""
        os.environ['AWS_ACCESS_KEY_ID'] = self.aws_access_key_id
        os.environ['AWS_SECRET_ACCESS_KEY'] = self.aws_secret_access_key
        os.environ['MLFLOW_S3_ENDPOINT_URL'] = self.mlflow_s3_endpoint_url


settings = Settings()
