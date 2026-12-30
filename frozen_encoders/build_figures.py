import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
from config import TABLES,FIGURES,ENCODERS,SHORT
import matplotlib.pyplot as plt
T=lambda n:pd.read_csv(TABLES/f'{n}.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.grid':True,'grid.color':'#e5e5e5','axes.axisbelow':True})
M=['TF-IDF + linear SVM']+list(ENCODERS)
COL=dict(zip(M,['#555555','#E69F00','#56B4E9','#0072B2'])); SH=SHORT
def save(f,n): f.savefig(FIGURES/f'{n}.png',dpi=300,bbox_inches='tight'); plt.close(f)
# 67 main
d=T('E1_main_results'); f,ax=plt.subplots(figsize=(7.5,3.6)); w=0.2
for i,m in enumerate(M):
    s=d[d.model==m].set_index('task').loc[list('ABCD')]; x=np.arange(4)+(i-1.5)*w
    err=[s.macroF1-s.ci_low,s.ci_high-s.macroF1]
    ax.bar(x,s.macroF1,w*0.9,color=COL[m],label=SH[m],yerr=err,error_kw=dict(lw=0.8,capsize=1.5,ecolor='#222'))
    for xi,v in zip(x,s.macroF1): ax.text(xi,v+0.025,f'{v:.2f}'.lstrip('0'),ha='center',fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels(['A  Stance (3)','B  Stance (4)','C  Rhetorical type (19)','D  Target (7)']); ax.set_ylim(0.4,1.0); ax.set_ylabel('Test macro-F1'); ax.legend(ncol=4,frameon=False,loc='upper right',fontsize=8)
ax.set_title('Frozen sentence encoders vs TF-IDF + SVM (error bars: 95% bootstrap CI)',fontsize=9,loc='left'); save(f,'fig67_encoder_vs_svm_macroF1')
# 68 confusion
c=T('E3_taskB_confusion'); labs=['HATE','NEUTRAL','SUPPORTIVE','COUNTER_SPEECH']; ab=['Hate','Neutral','Supp.','Counter']
f,axs=plt.subplots(1,4,figsize=(10,2.9))
for ax,m in zip(axs,M):
    s=c[c.model==m]; A=s[['pred_'+l for l in labs]].values.astype(float); P=A/A.sum(1,keepdims=True)*100
    ax.imshow(P,cmap='Blues',vmin=0,vmax=100); ax.grid(False)
    for i in range(4):
        for j in range(4): ax.text(j,i,f'{P[i,j]:.0f}',ha='center',va='center',color='white' if P[i,j]>55 else '#222',fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(ab,fontsize=7); ax.set_yticks(range(4)); ax.set_yticklabels(ab if m==M[0] else [],fontsize=7); ax.set_title(SH[m],fontsize=9)
    ax.set_xlabel('Predicted',fontsize=8)
axs[0].set_ylabel('True')
f.suptitle('Task B confusion matrices, row-normalised (% of true class)',fontsize=9,x=0.01,ha='left',y=1.04); save(f,'fig68_taskB_confusion_all_models')
# 69/70 per-label dot
def dot(tab,name,title,w=7,h=5.5):
    d=T(tab); order=d[d.model==M[0]].sort_values('f1').label.tolist(); f,ax=plt.subplots(figsize=(w,h))
    for m in M:
        s=d[d.model==m].set_index('label').loc[order]; ax.scatter(s.f1,range(len(order)),s=28 if m!=M[0] else 36,color=COL[m],label=SH[m],marker='D' if m==M[0] else 'o',zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([o.replace('_',' ').title() for o in order],fontsize=7.5); ax.set_xlabel('Test F1'); ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=8); ax.set_title(title,fontsize=9,loc='left',pad=22); save(f,name)
dot('E5_taskC_per_type','fig69_taskC_per_type_F1','Task C per-type F1 (types ordered by SVM F1)',7,5.8)
dot('E6_taskD_per_target','fig70_taskD_per_target_F1','Task D per-target F1 (targets ordered by SVM F1)',7,3.2)
# 71 robustness
r=T('E7_robustness_macroF1'); f,axs=plt.subplots(1,2,figsize=(8,3.2),sharey=True)
for ax,k in zip(axs,'AB'):
    s=r[r.task==k].set_index('model').loc[M]; x=np.arange(4); w=0.27
    for j,(c,l,col) in enumerate([('original','Original','#bbbbbb'),('slurs_masked','Slurs masked','#0072B2'),('spelling_normalized','Spelling normalised','#D55E00')]):
        ax.bar(x+(j-1)*w,s[c],w*0.92,color=col,label=l)
        for xi,v in zip(x+(j-1)*w,s[c]): ax.text(xi,v+0.006,f'{v:.3f}'[1:],ha='center',fontsize=6,rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([SH[m] for m in M]); ax.set_ylim(0.75,1.0); ax.set_title(f'Task {k}',fontsize=9,loc='left')
axs[0].set_ylabel('Test macro-F1'); axs[0].legend(frameon=False,fontsize=7,loc='upper right',ncol=1); save(f,'fig71_robustness')
# 72 identity swap
s=T('E8_identity_swap_pct_pred_negative').set_index('model').loc[M]; g=['original','gay','trans','bi','lesbian','nonbinary']; f,ax=plt.subplots(figsize=(7.5,3.2)); w=0.2
for i,m in enumerate(M):
    x=np.arange(6)+(i-1.5)*w; ax.bar(x,s.loc[m,g],w*0.9,color=COL[m],label=SH[m])
    for xi,v in zip(x,s.loc[m,g]): ax.text(xi,v+0.1,f'{v:.1f}',ha='center',fontsize=6)
ax.set_xticks(range(6)); ax.set_xticklabels(['Original','gay','trans','bi','lesbian','nonbinary']); ax.set_ylabel('% predicted negative'); ax.legend(frameon=False,ncol=4,fontsize=8,loc='upper right')
ax.set_title('Identity-term substitution on non-negative test comments naming a group (n = 1,007)',fontsize=9,loc='left'); save(f,'fig72_identity_swap')
# 73 errors
e=T('E9_error_categories_MPNet_taskB').sort_values('count_of_100'); f,ax=plt.subplots(figsize=(7.5,3.2))
ax.barh(e.category,e.count_of_100,color='#0072B2',height=0.65)
for i,v in enumerate(e.count_of_100): ax.text(v+0.6,i,str(v),va='center',fontsize=8)
ax.set_xlabel('Errors (of 100 sampled MPNet Task B errors)'); ax.set_title('Error categories, MPNet Task B (100 sampled errors)',fontsize=9,loc='left'); ax.tick_params(axis='y',labelsize=8); save(f,'fig73_error_categories_mpnet')
