# ─────────────────────────────────────────────────────────────
# VeritasScan — Entrenamiento en Google Colab
# Modelo: BETO (dccuchile/bert-base-spanish-wwm-cased)
# ─────────────────────────────────────────────────────────────

# ── Dependencias ───────────────────────────────────────────
!pip install transformers torch scikit-learn pandas accelerate -q

import re
import random
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import classification_report, f1_score

# ─────────────────────────────────────────────────────────────
# SEMILLA FIJA — Garantiza reproducibilidad
# Cambiar SEED para explorar diferentes resultados
# ─────────────────────────────────────────────────────────────
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
print(f"[INFO] Semilla fija: {SEED}")

# ─────────────────────────────────────────────────────────────
# Configuración de Hiperparámetros — Devlin et al. (2019)
# ─────────────────────────────────────────────────────────────
MODEL_NAME   = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LENGTH   = 512
BATCH_SIZE   = 16
LR           = 2e-5
WARMUP_RATIO = 0.1
NUM_LABELS   = 2
DROPOUT      = 0.1
EPOCHS       = 4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Dispositivo: {DEVICE}")
print(f"[INFO] LR={LR} | Batch={BATCH_SIZE} | Epochs={EPOCHS} | Dropout={DROPOUT} | Seed={SEED}")

# ─────────────────────────────────────────────────────────────
# Pipeline de Limpieza
# ─────────────────────────────────────────────────────────────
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

def limpiar_texto(texto):
    texto = limpiar_enlaces(texto)
    texto = limpiar_redes_sociales(texto)
    texto = limpiar_emojis_y_simbolos(texto)
    texto = normalizar_espacios(texto)
    return texto

# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────
class FakeNewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.textos    = [limpiar_texto(t) for t in df['text'].tolist()]
        self.etiquetas = df['label'].tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.textos[idx],
            max_length=MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids':      enc['input_ids'].squeeze(),
            'attention_mask': enc['attention_mask'].squeeze(),
            'token_type_ids': enc['token_type_ids'].squeeze(),
            'labels':         torch.tensor(self.etiquetas[idx], dtype=torch.long),
        }

# ─────────────────────────────────────────────────────────────
# Carga de Datos
# ─────────────────────────────────────────────────────────────
df_train = pd.read_csv('train.csv')
df_val   = pd.read_csv('val.csv')
print(f"\n[INFO] Train: {len(df_train)} noticias | Val: {len(df_val)} noticias")
print(f"[INFO] Train — Veraces: {(df_train['label']==0).sum()} | Falsas: {(df_train['label']==1).sum()}")
print(f"[INFO] Val   — Veraces: {(df_val['label']==0).sum()}   | Falsas: {(df_val['label']==1).sum()}\n")

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

# DataLoader con generador de semilla fija
g = torch.Generator()
g.manual_seed(SEED)

dl_train = DataLoader(
    FakeNewsDataset(df_train, tokenizer),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=g          # ← semilla fija en el shuffle
)
dl_val = DataLoader(
    FakeNewsDataset(df_val, tokenizer),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ─────────────────────────────────────────────────────────────
# Modelo
# ─────────────────────────────────────────────────────────────
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    hidden_dropout_prob=DROPOUT,
    attention_probs_dropout_prob=DROPOUT,
).to(DEVICE)

# ─────────────────────────────────────────────────────────────
# Optimizador y Scheduler
# ─────────────────────────────────────────────────────────────
optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps  = len(dl_train) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
print(f"[INFO] Total pasos: {total_steps} | Warmup: {warmup_steps}\n")

# ─────────────────────────────────────────────────────────────
# Bucle de Entrenamiento
# ─────────────────────────────────────────────────────────────
best_f1      = 0.0
historial    = []   # para comparar epochs al final

for epoch in range(1, EPOCHS + 1):

    # ── Entrenamiento ───────────────────────────
    model.train()
    total_loss = 0

    for batch in dl_train:
        optimizer.zero_grad()
        out = model(
            input_ids      = batch['input_ids'].to(DEVICE),
            attention_mask = batch['attention_mask'].to(DEVICE),
            token_type_ids = batch['token_type_ids'].to(DEVICE),
            labels         = batch['labels'].to(DEVICE),
        )
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += out.loss.item()

    avg_loss = total_loss / len(dl_train)

    # ── Validación ──────────────────────────────
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dl_val:
            out   = model(
                input_ids      = batch['input_ids'].to(DEVICE),
                attention_mask = batch['attention_mask'].to(DEVICE),
                token_type_ids = batch['token_type_ids'].to(DEVICE),
            )
            preds = torch.argmax(out.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch['labels'].numpy())

    f1 = f1_score(all_labels, all_preds, average='macro')
    historial.append({'epoch': epoch, 'loss': avg_loss, 'f1': f1})

    print(f"[Epoch {epoch}/{EPOCHS}] Loss: {avg_loss:.4f} | F1-Macro: {f1:.4f}")
    print(classification_report(all_labels, all_preds, target_names=["Veraz", "Falso"]))

    # ── Guardar mejor modelo ────────────────────
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), "model.pth")
        print(f"  ✓ Mejor modelo guardado (F1={best_f1:.4f})\n")
    else:
        print(f"  — Sin mejora (mejor hasta ahora: {best_f1:.4f})\n")

# ─────────────────────────────────────────────────────────────
# Resumen Final
# ─────────────────────────────────────────────────────────────
print("=" * 50)
print("  RESUMEN DEL ENTRENAMIENTO")
print("=" * 50)
print(f"  Seed utilizada : {SEED}")
for h in historial:
    marca = " ← MEJOR" if h['f1'] == best_f1 else ""
    print(f"  Epoch {h['epoch']}: Loss {h['loss']:.4f} | F1 {h['f1']:.4f}{marca}")
print(f"\n  Mejor F1-Macro : {best_f1:.4f}")
print("=" * 50)

# ─────────────────────────────────────────────────────────────
# Descarga del modelo
# ─────────────────────────────────────────────────────────────
from google.colab import files
files.download('model.pth')
print("\n[INFO] model.pth descargado correctamente.")