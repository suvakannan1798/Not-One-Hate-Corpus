import re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from config import DATASET, SPLIT, RES, N_BOOT

split_labels = lambda s: [t for t in str(s).split("|") if t]

MERGE = {"INSULT_AT_PERSON": "CONTEMPT_RIDICULE", "PROFANITY_ONLY": "CONTEMPT_RIDICULE"}
DROP_TYPE = "HATE_AT_OTHER_GROUP"
COLS = ["comment_id", "comment", "validity", "validity_group", "target_category", "topic_type", "comment_type"]
LABELS_B = ["HATE", "NEUTRAL", "SUPPORTIVE", "COUNTER_SPEECH"]


def load():
    """Dataset with the four task label columns and the fixed train/dev/test split."""
    cache = RES / "dataset_cache.pkl"
    if cache.exists():
        base = pd.read_pickle(cache)
    else:
        base = pd.read_excel(DATASET, sheet_name="enriched", usecols=COLS)
        base.to_pickle(cache)
    df = base.copy()
    df["vB"] = df.validity.replace({"OFFENSIVE": "HATE"})
    df["typesC"] = df.comment_type.map(lambda s: sorted({MERGE.get(t, t) for t in split_labels(s) if t != DROP_TYPE}))
    df["tgtD"] = df.target_category.map(lambda s: [t for t in split_labels(s) if t != "NONE"])
    sp = pd.read_csv(SPLIT)
    df = df.merge(sp, on="comment_id", how="left")
    assert df.split.notna().all(), "split file does not cover every comment"
    return df


# ---- input perturbations -------------------------------------------------------------------
LEET = str.maketrans({"4": "a", "@": "a", "0": "o", "3": "e", "1": "i", "$": "s", "5": "s"})
SLUR_PATTERN = (r"(fag+s?|fag+ot+s?|fgt|dykes?|tran+(?:y|ie|ies)|troons?|shemales?|he-?shes?|homos?|lesbos?|"
                r"sodomites?|poofs?|poofters?|trap)")


def mask(text):
    return re.sub(r"\b[\w@$*!]+\b",
                  lambda m: "[SLUR]" if re.fullmatch(SLUR_PATTERN, m.group(0).lower().translate(LEET).replace("*", "")) else m.group(0),
                  text)


NORMS = {"ppl": "people", "abt": "about", "jus": "just", "dont": "don't", "wanna": "want to", "tho": "though",
         "wat": "what", "alot": "a lot", "idk": "I don't know", "kno": "know", "lik": "like", "im": "I'm",
         "ur": "your", "thats": "that's", "definately": "definitely", "freind": "friend", "u": "you",
         "cant": "can't", "shouldnt": "shouldn't"}
_REG = re.compile(r"\b(" + "|".join(NORMS) + r")\b", re.I)
normalise = lambda s: s.str.replace(_REG, lambda m: NORMS[m.group(0).lower()], regex=True)

TERMS = ["gay", "trans", "bi", "lesbian", "nonbinary"]
GROUP = r"\b(?:gay|gays|lesbian|lesbians|trans|transgender|bi|bisexual|bisexuals|nonbinary|non-binary|enby)\b"


def swap_sets(te):
    """Non-negative test comments naming a group, in original form and with the group term replaced."""
    safe = te[(te.validity_group != "NEGATIVE") & te.comment.str.lower().str.contains(GROUP)]
    out = {"original": safe.comment}
    for g in TERMS:
        out[g] = safe.comment.str.replace(GROUP, g, case=False, regex=True)
    return safe, out


# ---- metrics -------------------------------------------------------------------------------
macro_f1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)


def bootstrap(y, p, f, q=None, n=N_BOOT):
    """95% percentile bootstrap CI of f(y, p); with q also the paired difference f(y, p) - f(y, q)."""
    rng = np.random.default_rng(0)
    N = len(y)
    y, p = np.asarray(y), np.asarray(p)
    q = None if q is None else np.asarray(q)
    s, d = [], []
    for _ in range(n):
        b = rng.choice(N, N)
        s.append(f(y[b], p[b]))
        if q is not None:
            d.append(s[-1] - f(y[b], q[b]))
    ci = np.percentile(s, [2.5, 97.5]).round(3).tolist()
    if q is None:
        return ci
    return ci, np.percentile(d, [2.5, 97.5]).round(3).tolist(), float(np.mean(np.array(d) <= 0))
