"""Baseline: TF-IDF + Logistic Regression (требование задания)."""
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, recall_score, precision_score, f1_score, confusion_matrix
)
from sklearn.pipeline import Pipeline

from config import DATA_DIR, MODELS_DIR, RANDOM_STATE, HIGH_PRIORITY
from preprocess import clean_text

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
BASELINE_PATH = os.path.join(MODELS_DIR, "baseline_logreg.joblib")


def main():
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    X_train = train["text"].map(clean_text)
    y_train = train["priority"]
    X_val = val["text"].map(clean_text)
    y_val = val["priority"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=10, max_features=2000)),
        ("clf", LogisticRegression(max_iter=200, random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    print("=" * 60)
    print("BASELINE: TF-IDF + Logistic Regression")
    print("Оценка на validation-выборке")
    print("=" * 60)
    print(classification_report(y_val, y_pred, target_names=["низкий", "средний", "высокий"]))

    recall_high = recall_score(y_val == HIGH_PRIORITY, y_pred == HIGH_PRIORITY)
    prec_high = precision_score(y_val == HIGH_PRIORITY, y_pred == HIGH_PRIORITY)
    f1_high = f1_score(y_val == HIGH_PRIORITY, y_pred == HIGH_PRIORITY)
    print(f"Recall (high):    {recall_high:.4f}")
    print(f"Precision (high): {prec_high:.4f}")
    print(f"F1 (high):        {f1_high:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_val, y_pred))

    joblib.dump(model, BASELINE_PATH)
    print(f"\n✅ Baseline сохранён: {BASELINE_PATH}")


if __name__ == "__main__":
    main()