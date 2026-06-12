"""
backend/main.py
───────────────
Punto de entrada del backend.
Responsabilidad única: inicializar FastAPI, cargar el modelo
y registrar las rutas de la API.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.model import cargar_modelo
from backend.core.tokenizer import cargar_tokenizador
from backend.api.routes import router, init_router

# ─────────────────────────────────────────────
# Inicialización de FastAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="VeritasScan — Fake News Detector API",
    description="Sistema de detección de noticias falsas basado en BETO",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Carga del modelo y tokenizador al arrancar
# ─────────────────────────────────────────────
tokenizer = cargar_tokenizador()
model     = cargar_modelo()

# Inyección de dependencias al router
init_router(model, tokenizer)

# Registro de rutas
app.include_router(router)


# ─────────────────────────────────────────────
# Entrypoint para `uv run serve`
# ─────────────────────────────────────────────
def start():
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
