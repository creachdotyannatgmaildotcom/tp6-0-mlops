# src/data/mini_dataset.py
"""
Mini dataset pour training demo rapide
10 exemples de Q&A sur le machine learning
"""
from datasets import Dataset

def get_mini_training_dataset():
    """
    Dataset minimal pour training ultra-rapide
    10 exemples seulement
    """
    data = {
        "instruction": [
            "Qu'est-ce que le machine learning?",
            "Explique le deep learning",
            "C'est quoi un neurone artificiel?",
            "Différence entre AI et ML?",
            "Qu'est-ce que le transfer learning?",
            "Explique le gradient descent",
            "C'est quoi une fonction de loss?",
            "Qu'est-ce que le overfitting?",
            "Explique le dropout",
            "C'est quoi le fine-tuning?",
        ],
        "response": [
            "Le machine learning est une méthode d'apprentissage automatique où les algorithmes apprennent des patterns dans les données.",
            "Le deep learning utilise des réseaux de neurones profonds avec plusieurs couches pour apprendre des représentations complexes.",
            "Un neurone artificiel est une unité de calcul qui prend des entrées, applique des poids et une fonction d'activation.",
            "L'AI est un concept large incluant toute intelligence artificielle, tandis que le ML est une sous-catégorie basée sur l'apprentissage.",
            "Le transfer learning réutilise un modèle pré-entraîné et l'adapte à une nouvelle tâche avec moins de données.",
            "Le gradient descent est un algorithme d'optimisation qui ajuste les paramètres pour minimiser la fonction de loss.",
            "La fonction de loss mesure l'erreur entre les prédictions du modèle et les vraies valeurs.",
            "Le overfitting arrive quand un modèle apprend trop bien les données d'entraînement mais généralise mal.",
            "Le dropout désactive aléatoirement des neurones pendant l'entraînement pour éviter le overfitting.",
            "Le fine-tuning consiste à ajuster un modèle pré-entraîné sur de nouvelles données spécifiques.",
        ]
    }
    
    return Dataset.from_dict(data)


def format_instruction(example):
    """Format exemple pour le modèle"""
    return {
        "text": f"Q: {example['instruction']}\nA: {example['response']}"
    }