"""Fine-tuning русской языковой модели ruBERT (PyTorch).

Основная модель по заданию: языковая модель для русского языка.
Используется cointegrated/rubert-tiny2 — лёгкий encoder-трансформер (~30 МБ),
обучение на CPU занимает ~10–15 минут.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report, recall_score, precision_score, f1_score, confusion_matrix
)

from config import DATA_DIR, MODELS_DIR, RANDOM_STATE, HIGH_PRIORITY

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
MODEL_NAME = "cointegrated/rubert-tiny2"
OUT_DIR = os.path.join(MODELS_DIR, "rubert")

BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
MAX_LEN = 128

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


class ComplaintsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            trues.extend(batch["labels"].numpy().tolist())
    return np.array(trues), np.array(preds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    print(f"Загрузка токенизатора и модели: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    model.to(device)

    train_ds = ComplaintsDataset(train["text"], train["priority"], tokenizer)
    val_ds = ComplaintsDataset(val["text"], val["priority"], tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        trues, preds = evaluate(model, val_loader, device)
        rec = recall_score(trues == HIGH_PRIORITY, preds == HIGH_PRIORITY)
        print(f"Эпоха {epoch}/{EPOCHS} | loss={avg_loss:.4f} | val Recall(high)={rec:.4f}")

    # финальная оценка
    trues, preds = evaluate(model, val_loader, device)
    print("=" * 60)
    print("ruBERT fine-tuning — оценка на validation")
    print("=" * 60)
    print(classification_report(trues, preds, target_names=["низкий", "средний", "высокий"]))
    print(f"Recall (high):    {recall_score(trues == HIGH_PRIORITY, preds == HIGH_PRIORITY):.4f}")
    print(f"Precision (high): {precision_score(trues == HIGH_PRIORITY, preds == HIGH_PRIORITY):.4f}")
    print(f"F1 (high):        {f1_score(trues == HIGH_PRIORITY, preds == HIGH_PRIORITY):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(trues, preds))

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"\n✅ Модель сохранена: {OUT_DIR}")


if __name__ == "__main__":
    main()