"""Assemble the result tables (CSV + one workbook) from the evaluation outputs."""
import json, pickle
import numpy as np, pandas as pd
from common import *
from config import RES, TABLES, ENCODERS

ENC = list(ENCODERS)
SVM = "TF-IDF + linear SVM"
RS = json.load(open(RES / "res_svm.json"))
R = {t: json.load(open(RES / f"res_{t}.json")) for t in ENC}
PII = json.load(open(RES / "pii.json"))
df = load()
T = {}

rows = []
for task in "ABCD":
    r = RS[task]
    rows.append(dict(model=SVM, task=task, macroF1=r["macroF1"], ci_low=r["ci"][0], ci_high=r["ci"][1],
                     acc_or_microF1=r.get("acc", r.get("microF1")), hamming=r.get("hamming")))
for t in ENC:
    for k in "ABCD":
        r = R[t][k]
        rows.append(dict(model=t, task=k, C_selected=r["C"], dev_macroF1=r["dev_macroF1"], macroF1=r["macroF1"],
                         ci_low=r["ci"][0], ci_high=r["ci"][1], acc_or_microF1=r.get("acc", r.get("microF1")),
                         hamming=r.get("hamming"), diff_vs_SVM=r["diff_vs_svm"], diff_ci_low=r["diff_ci"][0],
                         diff_ci_high=r["diff_ci"][1], p_diff_le0=r["p_le0"]))
T["E1_main_results"] = pd.DataFrame(rows)

rows = []
for l in LABELS_B:
    v = RS["B"]["report"][l]
    rows.append(dict(model=SVM, cls=l, f1=v["f1-score"], precision=v["precision"], recall=v["recall"], support=int(v["support"])))
for t in ENC:
    for l in LABELS_B:
        rows.append(dict(model=t, cls=l, f1=R[t]["perclassB"][l]["f1"]))
T["E2_taskB_per_class_F1"] = pd.DataFrame(rows)

rows = []
for name, cm in [(SVM, np.array(RS["cmB"]))] + [(t, np.array(R[t]["cmB"])) for t in ENC]:
    for i, l in enumerate(LABELS_B):
        rows.append(dict(model=name, true=l, **{"pred_" + p: int(cm[i][j]) for j, p in enumerate(LABELS_B)}, row_total=int(cm[i].sum())))
T["E3_taskB_confusion"] = pd.DataFrame(rows)

rows = []
for name, r in [(SVM, RS)] + [(t, R[t]) for t in ENC]:
    row = dict(model=name, cs_pred_as_hate=r["cmB"][3][0], cs_total=sum(r["cmB"][3]), hate_pred_as_cs=r["hate_to_cs"][0],
               hate_total=r["hate_to_cs"][1], cs_precision=r["cs_pr"][0], cs_recall=r["cs_pr"][1],
               cs_hate_with_slur=r["cs_hate_with_slur"][0], cs_with_slur=r["cs_hate_with_slur"][1],
               cs_hate_without_slur=r["cs_hate_without"][0], cs_without_slur=r["cs_hate_without"][1])
    rows.append(row)
T["E4_counter_speech_errors"] = pd.DataFrame(rows)

for tk, nm in [("C", "E5_taskC_per_type"), ("D", "E6_taskD_per_target")]:
    rows = []
    for l, v in RS[tk]["perlabel"].items():
        rows.append(dict(label=l, model=SVM, precision=v["precision"], recall=v["recall"], f1=v["f1"],
                         test_support=v["test_support"], train_support=v["train_support"]))
    for t in ENC:
        for l, v in R[t][tk]["perlabel"].items():
            rows.append(dict(label=l, model=t, precision=v["precision"], recall=v["recall"], f1=v["f1"], test_support=v["support"]))
    T[nm] = pd.DataFrame(rows)

rows = []
for name, r in [(SVM, RS)] + [(t, R[t]) for t in ENC]:
    for k in "AB":
        x = r[k]
        rows.append(dict(model=name, task=k, original=x["macroF1"], slurs_masked=x["mask"], mask_ci_low=x["mask_ci"][0],
                         mask_ci_high=x["mask_ci"][1], spelling_normalized=x["norm"], norm_ci_low=x["norm_ci"][0],
                         norm_ci_high=x["norm_ci"][1], delta_mask=round(x["mask"] - x["macroF1"], 3),
                         delta_norm=round(x["norm"] - x["macroF1"], 3), n_test_changed_by_masking=r["n_masked"]))
T["E7_robustness_macroF1"] = pd.DataFrame(rows)

d = pd.DataFrame([dict(model=SVM, **RS["swap"])] + [dict(model=t, **R[t]["swap"]) for t in ENC])
d["max_increase_pts"] = (d[TERMS].max(axis=1) - d["original"]).round(1)
T["E8_identity_swap_pct_pred_negative"] = d

for n in ("E9_error_categories_MPNet_taskB", "E9b_error_confusion_MPNet"):
    T[n] = pd.read_csv(TABLES / f"{n}.csv")

sp = df.groupby(["split", "validity"]).size().unstack(fill_value=0)
sp["total"] = sp.sum(axis=1)
T["E10_split_composition_by_validity"] = sp.reset_index()
T["E10b_split_by_sentiment"] = pd.DataFrame({s: df[df.split == s].validity_group.value_counts() for s in ["train", "dev", "test"]}) \
    .rename_axis("validity_group").reset_index()

rows = []
for k, v in PII.items():
    if isinstance(v, (int, float)):
        rows.append(dict(item=k, value=v))
    elif isinstance(v, dict) and k in ("ner_entity_mentions", "ner_comments_with"):
        rows += [dict(item=f"{k}:{a}", value=b) for a, b in v.items()]
T["E11_pii_scan_summary"] = pd.DataFrame(rows)

for k, v in T.items():
    v.to_csv(TABLES / f"{k}.csv", index=False)
with pd.ExcelWriter(RES / "Frozen_Encoder_Analysis_Tables.xlsx") as w:
    pd.DataFrame({"sheet": list(T), "rows": [len(v) for v in T.values()]}).to_excel(w, sheet_name="INDEX", index=False)
    for k, v in T.items():
        v.to_excel(w, sheet_name=k[:31], index=False)
print({k: len(v) for k, v in T.items()})
