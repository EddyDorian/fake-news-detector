"""
core/tokenizer.py
─────────────────
Configuración y carga del tokenizador de BETO.
Responsabilidad única: proveer el tokenizador listo para usar.

Usado por:
    - backend/api/routes.py  (inferencia)
    - backend/data/dataset.py (entrenamiento)
"""

from transformers import BertTokenizer

MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LENGTH = 512


def cargar_tokenizador() -> BertTokenizer:
    """Carga y retorna el tokenizador de BETO."""
    print(f"[INFO] Cargando tokenizador desde '{MODEL_NAME}'...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    print("[INFO] Tokenizador cargado correctamente.")
    return tokenizer


def tokenizar(texto: str, tokenizer: BertTokenizer) -> dict:
    """
    Tokeniza un texto con la configuración estándar de BETO.

    Parámetros:
        texto     : texto ya preprocesado por limpiar_texto()
        tokenizer : instancia de BertTokenizer

    Retorna:
        dict con input_ids, attention_mask y token_type_ids
    """
    return tokenizer(
        texto,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
