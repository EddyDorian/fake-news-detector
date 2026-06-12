"""
Evaluación Final - Dataset Bolivia (102 noticias)
==================================================
Lee test_bolivia.csv, pasa cada noticia por el modelo
y calcula las métricas finales para la tesis.

Uso:
    uv run python evaluate.py
"""

import re
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

# ─────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
MODEL_PATH = "model.pth"
TEST_CSV   = "data/test_bolivia.csv"
MAX_LENGTH = 512
NUM_LABELS = 2
DROPOUT    = 0.1
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# Pipeline de limpieza (idéntico a main.py)
# ─────────────────────────────────────────────
def limpiar_enlaces(texto):
    return re.sub(r'http\S+|www\S+|https\S+', '', str(texto))

def limpiar_redes_sociales(texto):
    texto = re.sub(r'@\w+', '', str(texto))
    texto = re.sub(r'#\w+', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def limpiar_emojis_y_simbolos(texto):
    texto = str(texto).replace('_', '')
    texto = re.sub(r'[^a-zA-Z0-9áéíóúÁÉÍÓÚñÑ\s.,!?¿¡]', '', texto)
    return re.sub(r'\.{2,}', '.', texto)

def normalizar_espacios(texto):
    texto = re.sub(r'\s+', ' ', str(texto))
    texto = re.sub(r'\s+([.,!?])', r'\1', texto)
    return texto.strip()

def limpiar_texto(texto: str) -> str:
    texto = limpiar_enlaces(texto)
    texto = limpiar_redes_sociales(texto)
    texto = limpiar_emojis_y_simbolos(texto)
    texto = normalizar_espacios(texto)
    return texto


# ─────────────────────────────────────────────
# Carga del modelo
# ─────────────────────────────────────────────
print(f"\n[INFO] Dispositivo: {DEVICE}")
print(f"[INFO] Cargando tokenizador...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

print(f"[INFO] Cargando modelo desde '{MODEL_PATH}'...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    hidden_dropout_prob=DROPOUT,
    attention_probs_dropout_prob=DROPOUT,
).to(DEVICE)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint)
model.eval()
print("[INFO] Modelo cargado correctamente.\n")


# ─────────────────────────────────────────────
# Carga del dataset Bolivia
# ─────────────────────────────────────────────
df = pd.read_csv(TEST_CSV)
print(f"[INFO] Dataset Bolivia: {len(df)} noticias")
print(f"       Veraces (0): {(df['label']==0).sum()} | Falsas (1): {(df['label']==1).sum()}\n")


# ─────────────────────────────────────────────
# Inferencia noticia por noticia
# ─────────────────────────────────────────────
all_preds  = []
all_probs  = []
all_labels = df['label'].tolist()

print("[INFO] Evaluando...")
for i, row in df.iterrows():
    texto_limpio = limpiar_texto(row['text'])

    encoding = tokenizer(
        texto_limpio,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    input_ids      = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    token_type_ids = encoding.get('token_type_ids', None)
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(DEVICE)

    with torch.no_grad():
        out   = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        probs = F.softmax(out.logits, dim=-1).squeeze().cpu().numpy()

    #pred = int(np.argmax(probs))
    UMBRAL = 0.35
    pred = 1 if probs[1] >= UMBRAL else 0
    all_preds.append(pred)
    all_probs.append(probs)

    # Progreso cada 10 noticias
    if (i + 1) % 10 == 0:
        print(f"  Procesadas: {i+1}/{len(df)}")

print(f"  Procesadas: {len(df)}/{len(df)}\n")


# ─────────────────────────────────────────────
# Métricas finales
# ─────────────────────────────────────────────
accuracy = accuracy_score(all_labels, all_preds)
f1_macro = f1_score(all_labels, all_preds, average='macro')
f1_veraz = f1_score(all_labels, all_preds, pos_label=0)
f1_falso = f1_score(all_labels, all_preds, pos_label=1)
cm       = confusion_matrix(all_labels, all_preds)

print("=" * 55)
print("  RESULTADOS — EVALUACIÓN FINAL (Dataset Bolivia)")
print("=" * 55)
print(f"\n  Accuracy:   {accuracy*100:.2f}%")
print(f"  F1-Macro:   {f1_macro:.4f}")
print(f"  F1-Veraz:   {f1_veraz:.4f}")
print(f"  F1-Falso:   {f1_falso:.4f}")

print(f"\n  Reporte detallado:")
print(classification_report(
    all_labels, all_preds,
    target_names=["Veraz", "Falso"]
))

print(f"  Matriz de Confusión:")
print(f"                 Pred Veraz   Pred Falso")
print(f"  Real Veraz  :     {cm[0][0]:^6}       {cm[0][1]:^6}")
print(f"  Real Falso  :     {cm[1][0]:^6}       {cm[1][1]:^6}")
print("\n" + "=" * 55)


# ─────────────────────────────────────────────
# Guardar resultados en CSV
# ─────────────────────────────────────────────
df['pred_label']      = all_preds
df['pred_etiqueta']   = df['pred_label'].map({0: 'Veraz', 1: 'Falso'})
df['real_etiqueta']   = df['label'].map({0: 'Veraz', 1: 'Falso'})
df['prob_veraz']      = [round(float(p[0])*100, 2) for p in all_probs]
df['prob_falso']      = [round(float(p[1])*100, 2) for p in all_probs]
df['correcto']        = df['pred_label'] == df['label']

df.to_csv('data/resultados_bolivia.csv', index=False, encoding='utf-8')
print(f"\n  ✓ Resultados guardados en: data/resultados_bolivia.csv")
print("=" * 55 + "\n")
