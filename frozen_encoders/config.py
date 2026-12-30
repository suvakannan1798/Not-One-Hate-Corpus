from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RES = BASE / "results" / "frozen_encoders"
EMB = RES / "embeddings"
TABLES = RES / "tables"
FIGURES = RES / "figures"
for d in (RES, EMB, TABLES, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

DATASET = DATA / "enriched_dataset.xlsx"
SPLIT = DATA / "split_seed42.csv"
ERROR_CODES = DATA / "error_categories_mpnet.csv"
ERROR_CODEBOOK = DATA / "error_category_codebook.csv"

ENCODERS = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
}
SHORT = {"TF-IDF + linear SVM": "SVM", "all-MiniLM-L6-v2": "MiniLM", "bge-small-en-v1.5": "bge-small", "all-mpnet-base-v2": "MPNet"}

SEED = 42
MAX_LEN = 128
EMBED_BATCH = 64
N_BOOT = 1000
C_GRID = [0.3, 1, 3, 10, 30, 100]
THRESHOLD_GRID = (0.05, 0.96, 0.05)
ERROR_SAMPLE_SIZE = 100
ERROR_SAMPLE_SEED = 0
