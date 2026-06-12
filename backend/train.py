"""
backend/train.py
────────────────
Script de entrenamiento del modelo.
Responsabilidad única: ejecutar el bucle de fine-tuning.

Uso:
    uv run train --train_csv data/train.csv --val_csv data/val.csv --epochs 4
"""

import argparse
import torch
import pandas as pd
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import classification_report, f1_score

from backend.core.model import cargar_modelo, get_device, MODEL_NAME
from backend.core.tokenizer import cargar_tokenizador
from backend.data.dataset import crear_dataloaders

# ─────────────────────────────────────────────
# Hiperparámetros — Devlin et al. (2019)
# ─────────────────────────────────────────────
LR           = 2e-5
WARMUP_RATIO = 0.1
DROPOUT      = 0.1
DEVICE       = get_device()


def train(args):
    print(f"[INFO] Dispositivo: {DEVICE}")
    print(f"[INFO] LR={LR} | Batch=16 | Epochs={args.epochs} | Dropout={DROPOUT}")

    # ── Carga de datos ─────────────────────────
    df_train = pd.read_csv(args.train_csv)
    df_val   = pd.read_csv(args.val_csv)
    print(f"[INFO] Train: {len(df_train)} noticias | Val: {len(df_val)} noticias")

    # ── Tokenizador y DataLoaders ───────────────
    tokenizer        = cargar_tokenizador()
    dl_train, dl_val = crear_dataloaders(df_train, df_val, tokenizer)

    # ── Modelo ─────────────────────────────────
    model = cargar_modelo()
    model.train()

    # ── Optimizador y Scheduler ─────────────────
    optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps  = len(dl_train) * args.epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"[INFO] Total pasos: {total_steps} | Warmup: {warmup_steps}\n")

    best_f1 = 0.0

    for epoch in range(1, args.epochs + 1):

        # ── Etapa de Entrenamiento ──────────────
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

        # ── Etapa de Validación ─────────────────
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in dl_val:
                out = model(
                    input_ids      = batch['input_ids'].to(DEVICE),
                    attention_mask = batch['attention_mask'].to(DEVICE),
                    token_type_ids = batch['token_type_ids'].to(DEVICE),
                )
                preds = torch.argmax(out.logits, dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch['labels'].numpy())

        f1 = f1_score(all_labels, all_preds, average='macro')

        print(f"[Epoch {epoch}/{args.epochs}] Loss: {avg_loss:.4f} | F1-Macro: {f1:.4f}")
        print(classification_report(all_labels, all_preds, target_names=["Veraz", "Falso"]))

        # ── Guardado del Mejor Modelo ───────────
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "model.pth")
            print(f"  ✓ Mejor modelo guardado (F1={best_f1:.4f})\n")

    print(f"[INFO] Entrenamiento finalizado. Mejor F1-Macro: {best_f1:.4f}")


# ─────────────────────────────────────────────
# Entrypoint para `uv run train`
# ─────────────────────────────────────────────
def main_cli():
    parser = argparse.ArgumentParser(description="Entrena el detector de Fake News con BETO")
    parser.add_argument("--train_csv", required=True, help="CSV de entrenamiento")
    parser.add_argument("--val_csv",   required=True, help="CSV de validación")
    parser.add_argument("--epochs",    type=int, default=4)
    train(parser.parse_args())


if __name__ == "__main__":
    main_cli()
