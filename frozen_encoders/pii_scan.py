"""Pattern and named-entity scan of the comment text."""
import re, json, collections
import pandas as pd, spacy
from config import DATASET, RES

T = pd.read_excel(DATASET, sheet_name="enriched", usecols=["comment"]).comment.astype(str)
pats = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "url": r"https?://\S+|www\.\S+",
    "url_placeholder": r"<URL>",
    "user_placeholder": r"@USER\b",
    "other_at_handle": r"(?<![\w@])@(?!USER\b)[A-Za-z0-9_]{2,}",
    "phone": r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)",
    "ip": r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
    "street_address": r"\b\d{1,5}\s+\w+\s+(?:street|st|avenue|ave|road|rd|lane|ln|blvd|drive|dr)\b",
}
res = {}
for k, p in pats.items():
    m = T.str.contains(p, flags=re.I, regex=True)
    res[k] = int(m.sum())
    if k in ("email", "other_at_handle", "phone", "ip", "street_address") and m.sum():
        res[k + "_examples"] = [re.search(p, t, re.I).group(0) for t in T[m].head(8)]
nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
ents, docs_with, names = collections.Counter(), collections.Counter(), collections.Counter()
for doc in nlp.pipe(T, batch_size=500):
    seen = set()
    for e in doc.ents:
        if e.label_ in ("PERSON", "GPE", "LOC", "FAC", "ORG"):
            ents[e.label_] += 1
            seen.add(e.label_)
            if e.label_ == "PERSON":
                names[e.text.strip().lower()] += 1
    for s in seen:
        docs_with[s] += 1
res["ner_entity_mentions"] = dict(ents)
res["ner_comments_with"] = dict(docs_with)
res["person_distinct"] = len(names)
res["person_top40"] = names.most_common(40)
json.dump(res, open(RES / "pii.json", "w"), indent=1, default=str)
print({k: v for k, v in res.items() if k != "person_top40"})
