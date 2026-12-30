"""Logistic-regression heads on frozen embeddings (Tasks A-D) with paired comparison to the SVM baseline,
robustness and identity-swap checks.   usage: python encoder_eval.py <encoder-key>"""
import sys, json, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, hamming_loss, precision_recall_fscore_support)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from common import *
from config import EMB, RES, C_GRID, THRESHOLD_GRID

key = sys.argv[1]
L = lambda n: np.load(EMB / f"{key}_{n}.npy")
df = load()
tr, dv, te = (df[df.split == s] for s in ("train", "dev", "test"))
Xtr, Xdv, Xte = L("train"), L("dev"), L("test")
svm = pickle.load(open(RES / "svm_preds.pkl", "rb"))
R, models = {"encoder": key}, {}

for task, col in [("A", "validity_group"), ("B", "vB")]:
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, tr[col])
        s = macro_f1(dv[col], m.predict(Xdv))
        if best is None or s > best[0]:
            best = (s, C, m)
    s, C, m = best
    p = m.predict(Xte)
    models[task] = m
    ci, dci, pv = bootstrap(te[col], p, macro_f1, q=svm[task])
    R[task] = dict(C=C, dev_macroF1=round(s, 3), macroF1=round(macro_f1(te[col], p), 3), ci=ci,
                   acc=round(accuracy_score(te[col], p), 3),
                   diff_vs_svm=round(macro_f1(te[col], p) - macro_f1(te[col], svm[task]), 3), diff_ci=dci, p_le0=pv)
    if task == "B":
        pB = p

for task, col in [("C", "typesC"), ("D", "tgtD")]:
    mlb = MultiLabelBinarizer()
    Ytr, Ydv, Yte = mlb.fit_transform(tr[col]), mlb.transform(dv[col]), mlb.transform(te[col])
    best = None
    for C in C_GRID:
        m = OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"), n_jobs=2).fit(Xtr, Ytr)
        s = f1_score(Ydv, m.predict(Xdv), average="macro", zero_division=0)
        if best is None or s > best[0]:
            best = (s, C, m)
    s, C, m = best
    Pd, Pt = m.predict_proba(Xdv), m.predict_proba(Xte)
    grid = np.arange(*THRESHOLD_GRID)
    th = []
    for j in range(Ytr.shape[1]):
        f = [f1_score(Ydv[:, j], Pd[:, j] >= x, zero_division=0) for x in grid]
        th.append(float(grid[int(np.argmax(f))]) if Ydv[:, j].sum() >= 3 else 0.5)
    P = (Pt >= np.array(th)).astype(int)
    ci, dci, pv = bootstrap(Yte, P, macro_f1, q=svm[task])
    pr, rc, f, sp = precision_recall_fscore_support(Yte, P, zero_division=0)
    R[task] = dict(C=C, dev_macroF1=round(s, 3), macroF1=round(macro_f1(Yte, P), 3), ci=ci,
                   microF1=round(f1_score(Yte, P, average="micro"), 3), hamming=round(hamming_loss(Yte, P), 4),
                   diff_vs_svm=round(macro_f1(Yte, P) - macro_f1(Yte, svm[task]), 3), diff_ci=dci, p_le0=pv,
                   perlabel={k: dict(precision=round(a, 3), recall=round(b, 3), f1=round(d, 3), support=int(e))
                             for k, a, b, d, e in zip(mlb.classes_, pr, rc, f, sp)})

# robustness
chg = (te.comment.map(mask) != te.comment).values
R["n_masked"] = int(chg.sum())
for task, col in [("A", "validity_group"), ("B", "vB")]:
    pm, pn = models[task].predict(L("te_mask")), models[task].predict(L("te_norm"))
    R[task].update(mask=round(macro_f1(te[col], pm), 3), mask_ci=bootstrap(te[col], pm, macro_f1),
                   norm=round(macro_f1(te[col], pn), 3), norm_ci=bootstrap(te[col], pn, macro_f1))
R["swap"] = {k: round(float((models["A"].predict(L("swap_" + k)) == "NEGATIVE").mean() * 100), 1)
             for k in ["original"] + TERMS}

# Task B diagnostics
R["cmB"] = confusion_matrix(te.vB, pB, labels=LABELS_B).tolist()
R["perclassB"] = {k: dict(f1=round(v, 3)) for k, v in zip(LABELS_B, f1_score(te.vB, pB, average=None, labels=LABELS_B))}
pr, rc, _, _ = precision_recall_fscore_support(te.vB, pB, labels=LABELS_B)
R["cs_pr"] = [round(pr[3], 3), round(rc[3], 3)]
cs, hate = (te.vB == "COUNTER_SPEECH").values, (te.vB == "HATE").values
R["cs_hate_with_slur"] = [int(((pB == "HATE") & cs & chg).sum()), int((cs & chg).sum())]
R["cs_hate_without"] = [int(((pB == "HATE") & cs & ~chg).sum()), int((cs & ~chg).sum())]
R["hate_to_cs"] = [int(((pB == "COUNTER_SPEECH") & hate).sum()), int(hate.sum())]

json.dump(R, open(RES / f"res_{key}.json", "w"), indent=1)
np.save(RES / f"predB_{key}.npy", pB)
print(key, {t: R[t]["macroF1"] for t in "ABCD"})
