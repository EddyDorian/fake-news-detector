"""
core/model.py
─────────────
Carga y configuración del modelo BertForSequenceClassification.
Responsabilidad única: proveer el modelo listo para inferencia.

Usado por:
    - backend/api/routes.py  (inferencia)
    - backend/train.py       (entrenamiento)
"""

import os
import torch
from transformers import BertForSequenceClassification

MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
MODEL_PATH = "model.pth"
NUM_LABELS = 2
DROPOUT    = 0.1
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_modelo(model_path: str = MODEL_PATH) -> BertForSequenceClassification:
    """
    Carga BertForSequenceClassification con los pesos de model.pth.
    Si no existe model.pth, usa los pesos base de BETO (sin fine-tuning).

    Parámetros:
        model_path : ruta al archivo model.pth

    Retorna:
        modelo en modo evaluación listo para inferencia
    """
    print(f"[INFO] Dispositivo: {DEVICE}")

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        hidden_dropout_prob=DROPOUT,
        attention_probs_dropout_prob=DROPOUT,
    ).to(DEVICE)

    if os.path.exists(model_path):
        print(f"[INFO] Cargando pesos desde '{model_path}'...")
        checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint)
        print("[INFO] Pesos cargados correctamente.")
    else:
        print(f"[WARN] '{model_path}' no encontrado. Usando pesos base de BETO.")

    model.eval()
    return model


def get_device() -> torch.device:
    """Retorna el dispositivo de cómputo disponible (cuda o cpu)."""
    return DEVICE
