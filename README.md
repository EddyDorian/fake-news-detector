# VeritasScan — Detector de Fake News

> Basado en **BETO** (`dccuchile/bert-base-spanish-wwm-cased`) · Tesis de Ingeniería  
> Arquitectura **modular** · Gestión de entorno con **uv**

---

## Estructura del Proyecto

```
fake_news_detector/
├── pyproject.toml               ← dependencias y scripts UV
├── Makefile                     ← comandos de conveniencia
├── prepare_data.py              ← preparación de datos
├── evaluate.py                  ← evaluación con dataset Bolivia
├── model.pth                    ← pesos del modelo entrenado
│
├── backend/
│   ├── __init__.py
│   ├── main.py                  ← inicializa FastAPI y rutas
│   ├── train.py                 ← bucle de entrenamiento
│   │
│   ├── core/                    ← lógica central compartida
│   │   ├── __init__.py
│   │   ├── preprocessing.py     ← limpiar_texto() y subfunciones
│   │   ├── model.py             ← carga de BertForSequenceClassification
│   │   └── tokenizer.py        ← configuración de BertTokenizer
│   │
│   ├── api/                     ← capa de API REST
│   │   ├── __init__.py
│   │   ├── schemas.py           ← NewsRequest, PredictionResponse
│   │   └── routes.py            ← endpoints /predict /health
│   │
│   └── data/                    ← capa de datos
│       ├── __init__.py
│       └── dataset.py           ← FakeNewsDataset, DataLoaders
│
├── frontend/
│   ├── index.html               ← estructura HTML
│   ├── styles.css               ← estilos y animaciones
│   └── app.js                   ← lógica e interactividad
│
└── data/
    ├── train.xlsx               ← corpus original entrenamiento
    ├── test.xlsx                ← corpus original prueba
    ├── dataset_bolivia.xlsx     ← dataset local Bolivia
    ├── train.csv                ← generado por prepare_data.py
    ├── val.csv                  ← generado por prepare_data.py
    └── test_bolivia.csv         ← generado por prepare_data.py
```

---

## Responsabilidad de cada Módulo

| Archivo | Responsabilidad única |
|---|---|
| `core/preprocessing.py` | Pipeline `limpiar_texto()` |
| `core/model.py` | Carga de BETO + `model.pth` |
| `core/tokenizer.py` | Configuración del `BertTokenizer` |
| `api/schemas.py` | Esquemas de entrada y salida |
| `api/routes.py` | Endpoints `/predict` y `/health` |
| `data/dataset.py` | `FakeNewsDataset` y `DataLoader` |
| `backend/main.py` | Inicialización de FastAPI |
| `backend/train.py` | Bucle de entrenamiento |
| `frontend/index.html` | Estructura HTML |
| `frontend/styles.css` | Estilos y animaciones |
| `frontend/app.js` | Lógica e interactividad |

---

## Setup Inicial

```bash
# 1. Instalar UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Fijar Python 3.12 para el proyecto
cd fake_news_detector
uv python install 3.12
uv python pin 3.12

# 3. Instalar dependencias
uv sync
```

---

## Flujo Completo

```bash
# Paso 1 — Preparar datos (una sola vez)
uv run python prepare_data.py

# Paso 2 — Entrenar el modelo
uv run train --train_csv data/train.csv --val_csv data/val.csv

# Paso 3 — Evaluar con dataset Bolivia
uv run python evaluate.py

# Paso 4 — Levantar el backend
uv run serve

# Paso 5 — Servir el frontend (otra terminal)
uv run python -m http.server 3000 --directory frontend
# → http://localhost:3000
```

---

## Comandos UV

| Comando | Descripción |
|---|---|
| `uv sync` | Instala dependencias |
| `uv run serve` | Levanta el backend en puerto 8000 |
| `uv run train --train_csv ... --val_csv ...` | Entrena el modelo |
| `uv run python prepare_data.py` | Prepara los datasets |
| `uv run python evaluate.py` | Evalúa con dataset Bolivia |
| `uv add <paquete>` | Añade una dependencia |

---

## Endpoint /predict

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"texto": "El presidente firmó un decreto económico hoy."}'
```

```json
{
  "etiqueta": "Veraz",
  "confianza": 87.43,
  "probabilidades": { "Veraz": 87.43, "Falso": 12.57 },
  "texto_procesado": "El presidente firm un decreto econmico hoy."
}
```

---

## Arquitectura del Modelo

| Componente | Detalle |
|---|---|
| Base | `dccuchile/bert-base-spanish-wwm-cased` |
| Arquitectura | `BertForSequenceClassification` |
| Clases | 2 (0: Veraz, 1: Falso) |
| Dropout | 0.1 |
| Max tokens | 512 |
| Mejor F1-Macro | 0.8638 (Epoch 4) |

---

## Hiperparámetros — Devlin et al. (2019)

| Parámetro | Valor |
|---|---|
| Learning Rate | 2×10⁻⁵ |
| Batch Size | 16 |
| Épocas | 4 |
| Warmup Ratio | 10% |
| Weight Decay | 0.01 |
| Optimizador | AdamW |
| Loss Function | CrossEntropyLoss |

---

## Nota sobre el modelo entrenado

El archivo `model.pth` no está incluido en este repositorio por su tamaño (420MB).
Para obtenerlo:

**Entrenar desde cero:**
1. Coloca tus CSVs en `data/`
2. Corre `uv run python prepare_data.py`
3. Entrena en Google Colab con `colab_train.py`
4. Copia `model.pth` a la raíz del proyecto
