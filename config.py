"""Общие настройки проекта."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DATASET_PATH = os.path.join(DATA_DIR, "complaints.csv")

# Классы приоритета
LABELS = {0: "низкий", 1: "средний", 2: "высокий"}
HIGH_PRIORITY = 2

RANDOM_STATE = 42
N_SAMPLES = 4000
TEST_SIZE = 0.2
VAL_SIZE = 0.1
TARGET_RECALL = 0.90

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)