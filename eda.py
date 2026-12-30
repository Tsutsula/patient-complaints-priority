"""Разведочный анализ данных (EDA) и паспорт датасета."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # без GUI-окна, просто сохраняем картинки
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATASET_PATH, DATA_DIR, LABELS

EDA_DIR = os.path.join(DATA_DIR, "eda")
os.makedirs(EDA_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATASET_PATH)

    # --- базовые метрики ---
    n = len(df)
    n_missing = int(df.isna().sum().sum())
    n_duplicates = int(df.duplicated().sum())
    df["text_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    # --- паспорт датасета ---
    lines = []
    lines.append("=" * 60)
    lines.append("ПАСПОРТ ДАТАСЕТА")
    lines.append("=" * 60)
    lines.append(f"Файл: {DATASET_PATH}")
    lines.append(f"Объём: {n} записей")
    lines.append(f"Колонки: {list(df.columns[:2])}")
    lines.append(f"Пропуски: {n_missing}")
    lines.append(f"Дубликаты: {n_duplicates}")
    lines.append("")
    lines.append("Распределение классов:")
    for label, name in LABELS.items():
        cnt = int((df["priority"] == label).sum())
        lines.append(f"  {label} ({name}): {cnt} ({cnt / n * 100:.1f}%)")
    lines.append("")
    lines.append("Длина текста (символы):")
    lines.append(f"  min={df['text_len'].min()}, "
                 f"mean={df['text_len'].mean():.1f}, "
                 f"max={df['text_len'].max()}")
    lines.append("Количество слов:")
    lines.append(f"  min={df['word_count'].min()}, "
                 f"mean={df['word_count'].mean():.1f}, "
                 f"max={df['word_count'].max()}")
    lines.append("=" * 60)

    passport = "\n".join(lines)
    print(passport)

    with open(os.path.join(EDA_DIR, "dataset_passport.txt"), "w", encoding="utf-8") as f:
        f.write(passport)

    # --- график 1: распределение классов ---
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="priority", palette="viridis")
    plt.title("Распределение классов приоритета")
    plt.xlabel("Приоритет (0=низкий, 1=средний, 2=высокий)")
    plt.ylabel("Количество жалоб")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "class_distribution.png"), dpi=120)
    plt.close()

    # --- график 2: длина текста по классам ---
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="priority", y="text_len", palette="viridis")
    plt.title("Длина текста жалобы по классам")
    plt.xlabel("Приоритет")
    plt.ylabel("Длина (символов)")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "text_length_by_class.png"), dpi=120)
    plt.close()

    # --- примеры по классам ---
    for label, name in LABELS.items():
        sample = df[df["priority"] == label]["text"].head(3).tolist()
        print(f"\nПримеры класса {label} ({name}):")
        for s in sample:
            print(f"  • {s}")

    print(f"\n✅ Паспорт и графики сохранены в: {EDA_DIR}")


if __name__ == "__main__":
    main()