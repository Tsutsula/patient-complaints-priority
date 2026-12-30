"""Разбиение датасета на train / val / test.

Тестовая выборка НЕ используется при обучении и подборе параметров
(требование методички, раздел 2.2).
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATASET_PATH, DATA_DIR, RANDOM_STATE, TEST_SIZE, VAL_SIZE
import os

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")


def main():
    df = pd.read_csv(DATASET_PATH)

    # сначала отделяем test (20%)
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["priority"]
    )
    # из оставшихся 80% отделяем val (10% от общего = 12.5% от train_val)
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=RANDOM_STATE,
        stratify=train_val["priority"]
    )

    train.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    val.to_csv(VAL_PATH, index=False, encoding="utf-8")
    test.to_csv(TEST_PATH, index=False, encoding="utf-8")

    print("✅ Разбиение выполнено:")
    print(f"   train: {len(train)} ({len(train) / len(df) * 100:.1f}%)")
    print(f"   val:   {len(val)} ({len(val) / len(df) * 100:.1f}%)")
    print(f"   test:  {len(test)} ({len(test) / len(df) * 100:.1f}%)")
    print("\nРаспределение классов по выборкам:")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        dist = part["priority"].value_counts(normalize=True).sort_index()
        print(f"   {name}: " + ", ".join(f"{k}={v:.2f}" for k, v in dist.items()))


if __name__ == "__main__":
    main()