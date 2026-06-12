"""
core/preprocessing.py
─────────────────────
Pipeline de preprocesamiento de texto.
Responsabilidad única: limpiar y normalizar el texto de las noticias.

Usado por:
    - backend/api/routes.py  (inferencia)
    - backend/train.py       (entrenamiento)
    - evaluate.py            (evaluación)

IMPORTANTE: No convierte a minúsculas, no elimina puntuación
ni stopwords — preserva rasgos estilométricos.
"""

import re


def limpiar_enlaces(texto: str) -> str:
    """Elimina URLs (http, https, www)."""
    return re.sub(r'http\S+|www\S+|https\S+', '', str(texto))


def limpiar_redes_sociales(texto: str) -> str:
    """Elimina menciones (@usuario) y hashtags (#tema)."""
    texto = re.sub(r'@\w+', '', str(texto))
    texto = re.sub(r'#\w+', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()


def limpiar_emojis_y_simbolos(texto: str) -> str:
    """
    Elimina emojis y símbolos especiales.
    Preserva: letras, números, acentos (á,é,í,ó,ú), ñ y puntuación básica.
    """
    texto = str(texto).replace('_', '')
    texto = re.sub(r'[^a-zA-Z0-9áéíóúÁÉÍÓÚñÑ\s.,!?¿¡]', '', texto)
    texto = re.sub(r'\.{2,}', '.', texto)  # colapsar puntos suspensivos
    return texto


def normalizar_espacios(texto: str) -> str:
    """Normaliza espacios múltiples y elimina espacios antes de puntuación."""
    texto = re.sub(r'\s+', ' ', str(texto))
    texto = re.sub(r'\s+([.,!?])', r'\1', texto)
    return texto.strip()


def limpiar_texto(texto: str) -> str:
    """
    Pipeline completo de limpieza en orden estricto:
        1. Elimina URLs
        2. Elimina menciones y hashtags
        3. Elimina emojis y símbolos (preserva acentos y ñ)
        4. Normaliza espacios
    """
    texto = limpiar_enlaces(texto)
    texto = limpiar_redes_sociales(texto)
    texto = limpiar_emojis_y_simbolos(texto)
    texto = normalizar_espacios(texto)
    return texto
