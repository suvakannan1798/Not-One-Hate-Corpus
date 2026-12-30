"""Stratified 80/10/10 split (by validity, seed 42) written to data/split_seed42.csv."""
import pandas as pd
from sklearn.model_selection import train_test_split
from config import DATASET, SPLIT, SEED

df = pd.read_excel(DATASET, sheet_name="enriched", usecols=["comment_id", "validity"])
tr, rest = train_test_split(df, test_size=0.2, stratify=df.validity, random_state=SEED)
dv, te = train_test_split(rest, test_size=0.5, stratify=rest.validity, random_state=SEED)
out = pd.concat([tr.assign(split="train"), dv.assign(split="dev"), te.assign(split="test")])[["comment_id", "split"]]
out.sort_values("comment_id").to_csv(SPLIT, index=False)
print("split sizes", len(tr), len(dv), len(te))
