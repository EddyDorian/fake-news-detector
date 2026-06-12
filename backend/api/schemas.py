"""
api/schemas.py
──────────────
Esquemas de validación de entrada y salida de la API.
Responsabilidad única: definir la estructura de los datos de la API.

Usado por:
    - backend/api/routes.py
"""

from pydantic import BaseModel


class NewsRequest(BaseModel):
    """Esquema de entrada del endpoint /predict."""
    texto: str

    class Config:
        json_schema_extra = {
            "example": {
                "texto": "El gobierno anunció hoy nuevas medidas económicas."
            }
        }


class PredictionResponse(BaseModel):
    """Esquema de salida del endpoint /predict."""
    etiqueta:        str    # "Veraz" o "Falso"
    confianza:       float  # Porcentaje [0.0 – 100.0]
    probabilidades:  dict   # {"Veraz": X, "Falso": Y}
    texto_procesado: str    # Texto tras limpiar_texto()
