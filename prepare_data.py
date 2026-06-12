"""
Preparación de Datos - Sistema de Detección de Fake News
=========================================================
Inputs:
    data/train.xlsx            → Corpus principal (entrenamiento)
    data/test.xlsx             → Corpus principal (prueba pública)
    data/dataset_bolivia.xlsx  → Dataset local Bolivia (prueba externa)

Outputs:
    data/train.csv             → 80% del corpus principal (entrenamiento)
    data/val.csv               → 20% del corpus principal (validación)
    data/test_bolivia.csv      → Dataset Bolivia limpio (evaluación final)
"""

import re
import pandas as pd
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# Pipeline de Preprocesamiento
# Preserva acentos, ñ y rasgos estilométricos
# ─────────────────────────────────────────────
def limpiar_enlaces(texto):
    texto = str(texto)
    return re.sub(r'http\S+|www\S+|https\S+', '', texto)

def limpiar_redes_sociales(texto):
    texto = str(texto)
    texto = re.sub(r'@\w+', '', texto)
    texto = re.sub(r'#\w+', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def limpiar_emojis_y_simbolos(texto):
    texto = str(texto)
    texto = texto.replace('_', '')
    # Mantener alfanuméricos, acentos, ñ y puntuación básica para BETO
    texto = re.sub(r'[^a-zA-Z0-9áéíóúÁÉÍÓÚñÑ\s.,!?¿¡]', '', texto)
    texto = re.sub(r'\.{2,}', '.', texto)  # Colapsar puntos suspensivos
    return texto

def normalizar_espacios(texto):
    texto = str(texto)
    texto = re.sub(r'\s+', ' ', texto)
    # Eliminar espacios antes de puntuación: "hola ." -> "hola."
    texto = re.sub(r'\s+([.,!?])', r'\1', texto)
    return texto.strip()

def aplicar_pipeline_limpieza(df):
    """Aplica el flujo completo de limpieza a la columna 'text'."""
    df['text'] = df['text'].apply(limpiar_enlaces)
    df['text'] = df['text'].apply(limpiar_redes_sociales)
    df['text'] = df['text'].apply(limpiar_emojis_y_simbolos)
    df['text'] = df['text'].apply(normalizar_espacios)
    return df


# ─────────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────────
# Mapeo unificado de etiquetas a 0 (Veraz) y 1 (Falso)
MAPEO_ETIQUETAS = {
    'true':      0,
    'verdadero': 0,
    'real':      0,
    'fake':      1,
    'falso':     1,
    'false':     1,
}

def normalizar_columnas(df):
    """Convierte todos los nombres de columnas a minúsculas sin espacios."""
    df.columns = [c.lower().strip() for c in df.columns]
    return df

def codificar_etiquetas(df):
    """
    Crea la columna 'label' a partir de 'category'.
    0 = Veraz, 1 = Falso
    """
    df['label'] = (
        df['category']
        .astype(str)
        .str.lower()
        .str.strip()
        .map(MAPEO_ETIQUETAS)
    )
    antes = len(df)
    df = df.dropna(subset=['label'])
    despues = len(df)
    if antes != despues:
        print(f"  [WARN] {antes - despues} filas eliminadas por etiquetas no reconocidas.")
    df['label'] = df['label'].astype(int)
    return df

def reporte(df, nombre):
    """Imprime un resumen del dataset."""
    total   = len(df)
    falsas  = int(df['label'].sum())
    veraces = total - falsas
    print(f"  {nombre}: {total} noticias | {veraces} Veraces (0) | {falsas} Falsas (1)")


# ─────────────────────────────────────────────
# 1. Corpus Principal (train.xlsx + test.xlsx)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  PASO 1 — Corpus Principal")
print("="*55)

df_train_raw = pd.read_excel('data/train.xlsx')
df_test_raw  = pd.read_excel('data/test.xlsx')
print(f"  Cargado: train.xlsx ({len(df_train_raw)}) + test.xlsx ({len(df_test_raw)})")

# Normalizar columnas
df_train_raw = normalizar_columnas(df_train_raw)
df_test_raw  = normalizar_columnas(df_test_raw)

# Renombrar columna 'topics' a 'topic' si existe en test
if 'topics' in df_test_raw.columns:
    df_test_raw = df_test_raw.rename(columns={'topics': 'topic'})

# Unir ambos datasets
df_publico = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
print(f"  Unidos: {len(df_publico)} noticias en total")

# Codificar etiquetas
df_publico = codificar_etiquetas(df_publico)

# Limpieza técnica
df_publico = aplicar_pipeline_limpieza(df_publico)

# División estratificada 80/20
df_train_final, df_val_final = train_test_split(
    df_publico,
    test_size=0.20,
    stratify=df_publico['label'],
    random_state=42
)

print("\n  Resultado tras división 80/20:")
reporte(df_train_final, "Train (80%)")
reporte(df_val_final,   "Val   (20%)")


# ─────────────────────────────────────────────
# 2. Dataset Bolivia (prueba externa)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  PASO 2 — Dataset Local Bolivia")
print("="*55)

df_bolivia = pd.read_excel('data/dataset_bolivia.xlsx')
print(f"  Cargado: dataset_bolivia.xlsx ({len(df_bolivia)} noticias)")

df_bolivia = normalizar_columnas(df_bolivia)
df_bolivia = codificar_etiquetas(df_bolivia)
df_bolivia = aplicar_pipeline_limpieza(df_bolivia)

print("\n  Resultado:")
reporte(df_bolivia, "Test Bolivia")


# ─────────────────────────────────────────────
# 3. Guardar CSVs
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  PASO 3 — Guardando archivos")
print("="*55)

df_train_final.to_csv('data/train.csv', index=False, encoding='utf-8')
df_val_final.to_csv('data/val.csv',     index=False, encoding='utf-8')
df_bolivia.to_csv('data/test_bolivia.csv', index=False, encoding='utf-8')

print("  ✓ data/train.csv")
print("  ✓ data/val.csv")
print("  ✓ data/test_bolivia.csv")


# ─────────────────────────────────────────────
# 4. Resumen final
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  RESUMEN FINAL")
print("="*55)
reporte(df_train_final, "Entrenamiento (train.csv)  ")
reporte(df_val_final,   "Validación    (val.csv)    ")
reporte(df_bolivia,     "Prueba Bolivia(test_bolivia.csv)")
print("\n  Archivos listos para la etapa de Modelado.")
print("="*55 + "\n")
