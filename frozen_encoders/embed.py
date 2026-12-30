"""Embed every text set needed by the evaluation with a frozen sentence encoder.
usage: python embed.py <encoder-key>   (keys in config.ENCODERS)"""
import sys, time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from common import *
from config import ENCODERS, EMB, MAX_LEN, EMBED_BATCH

key = sys.argv[1]
df = load()
te = df[df.split == "test"]
model = SentenceTransformer(ENCODERS[key], device="cuda" if torch.cuda.is_available() else "cpu")
model.max_seq_length = MAX_LEN


def enc(texts, name):
    t = time.time()
    E = model.encode(list(texts), batch_size=EMBED_BATCH, normalize_embeddings=True, show_progress_bar=False)
    np.save(EMB / f"{key}_{name}.npy", E)
    print(key, name, E.shape, f"{time.time() - t:.0f}s", flush=True)


enc(te.comment.map(mask), "te_mask")
enc(normalise(te.comment), "te_norm")
_, sets = swap_sets(te)
for k, v in sets.items():
    enc(v, "swap_" + k)
enc(te.comment, "test")
enc(df[df.split == "dev"].comment, "dev")
enc(df[df.split == "train"].comment, "train")
