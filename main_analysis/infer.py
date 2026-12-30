# Transformer inference: RoBERTa sentiment + GoEmotions + MiniLM embeddings. Sorted-by-length batching, checkpointed.
import pandas as pd, numpy as np, torch, time, sys, os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
df=pd.read_pickle('raw.pkl'); texts=df.comment.tolist(); n=len(texts)
MAXLEN=256
def run(name,out,sigmoid):
    if os.path.exists(out): return
    tok=AutoTokenizer.from_pretrained(name); m=AutoModelForSequenceClassification.from_pretrained(name).eval()
    lens=[len(tok(t,add_special_tokens=True)['input_ids']) for t in texts]
    trunc=int(sum(l>MAXLEN for l in lens)); print(name,'tokens>',MAXLEN,':',trunc,'max',max(lens),flush=True)
    order=np.argsort(lens); res=np.zeros((n,m.config.num_labels),dtype=np.float32); t0=time.time(); B=32
    for i in range(0,n,B):
        idx=order[i:i+B]
        enc=tok([texts[j] for j in idx],padding=True,truncation=True,max_length=MAXLEN,return_tensors='pt')
        with torch.no_grad(): lg=m(**enc).logits
        res[idx]=(torch.sigmoid(lg) if sigmoid else torch.softmax(lg,-1)).numpy()
        if (i//B)%50==0: print(name,i,n,round(time.time()-t0),'s',flush=True)
    labels=[m.config.id2label[i] for i in range(m.config.num_labels)]
    pd.DataFrame(res,columns=labels).assign(n_tokens=lens,truncated=np.array(lens)>MAXLEN).to_pickle(out)
run("cardiffnlp/twitter-roberta-base-sentiment-latest","roberta.pkl",False)
run("SamLowe/roberta-base-go_emotions","emotion.pkl",True)
if not os.path.exists('emb.npy'):
    from sentence_transformers import SentenceTransformer
    st=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); np.save('emb.npy',st.encode(texts,batch_size=64,show_progress_bar=False))
print('DONE',flush=True)
