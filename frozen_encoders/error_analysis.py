"""Error analysis of the MPNet Task B test predictions: 100 sampled errors, category counts, confusion."""
import numpy as np, pandas as pd
from common import *
from config import RES, TABLES, ERROR_CODES, ERROR_CODEBOOK, ERROR_SAMPLE_SIZE, ERROR_SAMPLE_SEED

df = load()
te = df[df.split == "test"].reset_index(drop=True)
te["pred"] = np.load(RES / "predB_all-mpnet-base-v2.npy")
err = te[te.vB != te.pred]
sample = err.sample(ERROR_SAMPLE_SIZE, random_state=ERROR_SAMPLE_SEED)[["comment_id", "comment", "vB", "pred"]]
codes = pd.read_csv(ERROR_CODES)[["comment_id", "category_no"]]
s = sample.merge(codes, on="comment_id", how="left")
assert s.category_no.notna().all(), "every sampled error needs a category code"
names = pd.read_csv(ERROR_CODEBOOK).set_index("category_no").category
cnt = s.category_no.astype(int).value_counts().sort_index()
pd.DataFrame({"category_no": cnt.index, "category": names.loc[cnt.index].values, "count_of_100": cnt.values}) \
    .to_csv(TABLES / "E9_error_categories_MPNet_taskB.csv", index=False)
pd.crosstab(s.vB, s.pred).reset_index().to_csv(TABLES / "E9b_error_confusion_MPNet.csv", index=False)
s[["comment_id", "vB", "pred", "category_no"]].rename(columns={"category_no": "cat"}) \
    .to_csv(TABLES / "E9c_error_sample_ids_categories.csv", index=False)
print(len(err), "errors;", len(s), "sampled")
print(cnt)
