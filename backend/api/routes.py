"""
api/routes.py
─────────────
Definición de los endpoints de la API REST.
Responsabilidad única: recibir peticiones y retornar respuestas.

Endpoints:
    GET  /        → health check básico
    GET  /health  → health check detallado
    POST /predict → predicción de veracidad
"""

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException

from backend.core.preprocessing import limpiar_texto
from backend.core.tokenizer import tokenizar
from backend.core.model import get_device
from backend.api.schemas import NewsRequest, PredictionResponse

router = APIRouter()

# Referencias al modelo y tokenizador (inyectadas desde main.py)
_model     = None
_tokenizer = None


def init_router(model, tokenizer):
    """Inyecta el modelo y tokenizador al router."""
    global _model, _tokenizer
    _model     = model
    _tokenizer = tokenizer


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@router.get("/", tags=["Health"])
def root():
    return {"status": "ok", "model": "dccuchile/bert-base-spanish-wwm-cased"}


@router.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "device": str(get_device())}


@router.post("/predict", response_model=PredictionResponse, tags=["Predicción"])
def predict(request: NewsRequest):
    """
    Recibe el texto de una noticia y retorna:
    - **etiqueta**: 'Veraz' o 'Falso'
    - **confianza**: porcentaje de certeza del modelo
    - **probabilidades**: distribución completa por clase
    - **texto_procesado**: texto tras el pipeline de limpieza
    """
    if not request.texto or not request.texto.strip():
        raise HTTPException(
            status_code=422,
            detail="El campo 'texto' no puede estar vacío."
        )

    # 1. Preprocesamiento
    texto_limpio = limpiar_texto(request.texto)
    if not texto_limpio.strip():
        raise HTTPException(
            status_code=422,
            detail="El texto queda vacío tras el preprocesamiento."
        )

    # 2. Tokenización
    DEVICE   = get_device()
    encoding = tokenizar(texto_limpio, _tokenizer)

    input_ids      = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    token_type_ids = encoding.get('token_type_ids', None)
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(DEVICE)

    # 3. Inferencia
    with torch.no_grad():
        out   = _model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        probs = F.softmax(out.logits, dim=-1).squeeze().cpu().numpy()

    # 4. Decodificación
    idx_pred  = int(np.argmax(probs))
    etiqueta  = {0: "Veraz", 1: "Falso"}[idx_pred]
    confianza = round(float(probs[idx_pred]) * 100, 2)

    return PredictionResponse(
        etiqueta=etiqueta,
        confianza=confianza,
        probabilidades={
            "Veraz": round(float(probs[0]) * 100, 2),
            "Falso": round(float(probs[1]) * 100, 2),
        },
        texto_procesado=texto_limpio,
    )
