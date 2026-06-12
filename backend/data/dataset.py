"""
data/dataset.py
───────────────
Dataset de PyTorch y configuración del DataLoader.
Responsabilidad única: preparar los datos para el entrenamiento.

Usado por:
    - backend/train.py
"""

import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

from backend.core.preprocessing import limpiar_texto
from backend.core.tokenizer import MAX_LENGTH

BATCH_SIZE = 16


class FakeNewsDataset(Dataset):
    """
    Dataset de PyTorch para noticias etiquetadas.

    Parámetros:
        df        : DataFrame con columnas 'text' y 'label'
        tokenizer : instancia de BertTokenizer
    """

    def __init__(self, df: pd.DataFrame, tokenizer: BertTokenizer):
        self.textos    = [limpiar_texto(t) for t in df['text'].tolist()]
        self.etiquetas = df['label'].tolist()
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.textos)

    def __getitem__(self, idx: int) -> dict:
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


def crear_dataloaders(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    tokenizer: BertTokenizer,
    batch_size: int = BATCH_SIZE
) -> tuple[DataLoader, DataLoader]:
    """
    Crea los DataLoaders de entrenamiento y validación.

    Parámetros:
        df_train   : DataFrame de entrenamiento
        df_val     : DataFrame de validación
        tokenizer  : instancia de BertTokenizer
        batch_size : tamaño del batch (default: 16)

    Retorna:
        (dl_train, dl_val) — tupla de DataLoaders
    """
    dl_train = DataLoader(
        FakeNewsDataset(df_train, tokenizer),
        batch_size=batch_size,
        shuffle=True       # mezcla en cada epoch
    )
    dl_val = DataLoader(
        FakeNewsDataset(df_val, tokenizer),
        batch_size=batch_size,
        shuffle=False      # no mezcla en validación
    )
    return dl_train, dl_val
