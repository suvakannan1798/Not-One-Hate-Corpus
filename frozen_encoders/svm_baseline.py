"""TF-IDF (word 1-2 + char_wb 2-5) + linear SVM baseline for Tasks A-D, with robustness and identity-swap checks."""
import json, pickle
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, hamming_loss,
                             precision_recall_fscore_support)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from common import *
from config import RES

df = load()
tr, te = df[df.split == "train"], df[df.split == "test"]
wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
Xtr = hstack([wv.fit_transform(tr.comment), cv.fit_transform(tr.comment)]).tocsr()
feat = lambda s: hstack([wv.transform(s), cv.transform(s)]).tocsr()
Xte = feat(te.comment)

R, preds, clfs = {}, {}, {}
for task, col in [("A", "validity_group"), ("B", "vB")]:
    clf = LinearSVC(C=0.5, class_weight="balanced").fit(Xtr, tr[col])
    p = clf.predict(Xte)
    preds[task], clfs[task] = p, clf
    rep = classification_report(te[col], p, digits=3, output_dict=True)
    R[task] = dict(macroF1=round(macro_f1(te[col], p), 3), ci=bootstrap(te[col], p, macro_f1),
                   acc=round(accuracy_score(te[col], p), 3),
                   report={k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score", "support")}
                           for k, v in rep.items() if isinstance(v, dict)})
for task, col in [("C", "typesC"), ("D", "tgtD")]:
    mlb = MultiLabelBinarizer()
    Ytr, Yte = mlb.fit_transform(tr[col]), mlb.transform(te[col])
    clf = OneVsRestClassifier(LinearSVC(C=0.5, class_weight="balanced")).fit(Xtr, Ytr)
    P = clf.predict(Xte)
    preds[task] = P
    pr, rc, f, s = precision_recall_fscore_support(Yte, P, zero_division=0)
    R[task] = dict(macroF1=round(macro_f1(Yte, P), 3), ci=bootstrap(Yte, P, macro_f1),
                   microF1=round(f1_score(Yte, P, average="micro"), 3), hamming=round(hamming_loss(Yte, P), 4),
                   perlabel={c: dict(precision=round(a, 3), recall=round(b, 3), f1=round(d, 3), test_support=int(e), train_support=int(t))
                             for c, a, b, d, e, t in zip(mlb.classes_, pr, rc, f, s, Ytr.sum(0))})

# robustness (Tasks A, B)
for task, col in [("A", "validity_group"), ("B", "vB")]:
    pm = clfs[task].predict(feat(te.comment.map(mask)))
    pn = clfs[task].predict(feat(normalise(te.comment)))
    R[task].update(mask=round(macro_f1(te[col], pm), 3), mask_ci=bootstrap(te[col], pm, macro_f1),
                   norm=round(macro_f1(te[col], pn), 3), norm_ci=bootstrap(te[col], pn, macro_f1))
R["n_masked"] = int((te.comment.map(mask) != te.comment).sum())

# identity-term substitution
safe, sets = swap_sets(te)
R["swap"] = {k: round(float((clfs["A"].predict(feat(v)) == "NEGATIVE").mean() * 100), 1) for k, v in sets.items()}
R["n_swap"] = int(len(safe))

# Task B confusion and counter-speech errors
pB = preds["B"]
R["cmB"] = confusion_matrix(te.vB, pB, labels=LABELS_B).tolist()
pr, rc, _, _ = precision_recall_fscore_support(te.vB, pB, labels=LABELS_B)
R["cs_pr"] = [round(pr[3], 3), round(rc[3], 3)]
chg = (te.comment.map(mask) != te.comment).values
cs, hate = (te.vB == "COUNTER_SPEECH").values, (te.vB == "HATE").values
R["cs_hate_with_slur"] = [int(((pB == "HATE") & cs & chg).sum()), int((cs & chg).sum())]
R["cs_hate_without"] = [int(((pB == "HATE") & cs & ~chg).sum()), int((cs & ~chg).sum())]
R["hate_to_cs"] = [int(((pB == "COUNTER_SPEECH") & hate).sum()), int(hate.sum())]
R["perclassB"] = {k: dict(f1=round(v, 3)) for k, v in zip(LABELS_B, f1_score(te.vB, pB, average=None, labels=LABELS_B))}

json.dump(R, open(RES / "res_svm.json", "w"), indent=1)
pickle.dump(preds, open(RES / "svm_preds.pkl", "wb"))
print({t: R[t]["macroF1"] for t in "ABCD"})
