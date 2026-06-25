# src/transfert_learning1.py
"""
Transfer Learning avec LoRA - TP2 avec MinIO
Version: Corrigée (credentials)
"""

import os
from pathlib import Path
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import mlflow


@dataclass
class Config:
    """Configuration du pipeline"""
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: Path = Path("./models/qwen-lora")
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1


class TransferLearningPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.tokenizer = None

    def load_model_and_tokenizer(self):
        print(f"Chargement du modèle : {self.config.base_model}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,  # torch_dtype (pas dtype)
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)

        # Gérer pad_token manquant
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Modèle et tokenizer chargés")

    def apply_lora(self):
        print("Application de LoRA...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        print("LoRA appliqué :")
        self.model.print_trainable_parameters()

    def save_model(self):
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)
        print(f"Modèle sauvegardé : {self.config.output_dir}")

    def test_inference(self, prompt: str = None):
        if prompt is None:
            prompt = "Explique ce qu'est le Transfer Learning."

        print(f"\nTest: {prompt}\n")

        # Utiliser self.model (pas recharger)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("Réponse :")
        print(response)
        print()

        return response

    def run(self):
        # ================================================================
        # CONFIGURATION CREDENTIALS MINIO (CRITIQUE!)
        # ================================================================
        # Ces variables DOIVENT être définies pour que boto3 puisse
        # uploader vers MinIO depuis le script Python local

        os.environ["AWS_ACCESS_KEY_ID"] = "minioadmin"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "minioadmin"
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"

        # Configuration MLflow
        mlflow_tracking_uri = "http://localhost:5000"
        mlflow.set_tracking_uri(mlflow_tracking_uri)

        print(f"MLflow: {mlflow_tracking_uri}")
        print(f"MinIO: http://localhost:9000")
        print(f"Credentials: minioadmin")
        print()

        # Vérification connexion
        try:
            mlflow.get_tracking_uri()
            print("Connexion MLflow OK")
        except Exception as e:
            print(f"Erreur: {e}")
            print("Vérifier: docker compose ps")
            return
        
        # Configuration experiment
        mlflow.set_experiment("transfer-learning-llm-tp2")
        
        # Run MLflow
        with mlflow.start_run(run_name="qwen-lora-minio") as run:
            
            # Log params
            mlflow.log_params({
                "base_model": self.config.base_model,
                "lora_r": self.config.lora_r,
                "lora_alpha": self.config.lora_alpha,
                "lora_dropout": self.config.lora_dropout,
            })
            
            # Log tags
            mlflow.set_tags({
                "tp": "tp2",
                "artifact_store": "minio",
                "model_type": "qwen-1.5b",
            })

            # Pipeline
            self.load_model_and_tokenizer()
            self.apply_lora()
            
            # Log métriques
            trainable_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            total_params = sum(p.numel() for p in self.model.parameters())
            
            mlflow.log_metrics({
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_percent": (trainable_params / total_params) * 100,
            })
            
            self.save_model()

            # Upload vers MinIO
            print("Upload artifacts vers MinIO...")
            mlflow.log_artifacts(
                str(self.config.output_dir),
                artifact_path="model"
            )
            print("Artifacts uploadés")

            # Test inference
            response = self.test_inference()
            mlflow.log_text(response, "inference_sample.txt")

            # Résumé
            print(f"\n{'='*60}")
            print(f"Expérience terminée!")
            print(f"Run ID: {run.info.run_id}")
            print(f"MLflow UI: {mlflow_tracking_uri}")
            print(f"MinIO UI: http://localhost:9001")
            print(f"{'='*60}\n")


if __name__ == "__main__":
    config = Config()
    pipeline = TransferLearningPipeline(config)
    pipeline.run()