"""Export report-ready A/C/F charts from saved results; no model execution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/phase7';OUT.mkdir(exist_ok=True)
models=['ridge','tree','forest','adaboost','gradient_boosting','xgboost','lightgbm','catboost']
groups=['location','property','epc','history','time']
a=json.loads((ROOT/'runs/phase6/4bc096eda246/ablate.json').read_text())
x=json.loads((ROOT/'runs/phase6_explanations/58af1ca08759/complete.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
for ax,values,title in [(axes[0],[[a[m+'_'+g]['mae_gbp']-a[m+'_none']['mae_gbp'] for g in groups] for m in models],'A · Remove a feature group'),(axes[1],[[next(v for k,v in x.items() if k.startswith('train/original/'+m+'-'))['groups'][g]['mean_mae_increase_gbp'] for g in groups] for m in models],'F · Permute a feature group')]:
 values=np.array(values)/1000;bound=max(abs(values.min()),abs(values.max()));im=ax.imshow(values,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
 ax.set_xticks(range(5),groups,rotation=30,ha='right');ax.set_yticks(range(8),models);ax.set_title(title)
 for i in range(8):
  for j in range(5):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if abs(values[i,j])>bound*.55 else 'black',fontsize=9)
 fig.colorbar(im,ax=ax,label='Increase in validation MAE (£ thousands)',shrink=.8)
fig.suptitle('Feature reliance across model families',fontsize=16)
fig.savefig(OUT/'feature_analysis.png',dpi=180);plt.close(fig)
r=pd.read_csv(ROOT/'reports/phase5/benchmark.csv');r=r[~r.name.isin(['median','neighbourhood','ols'])]
fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
for rep,rows in r.groupby('representation'):ax.scatter(rows.training_seconds,rows.mae_gbp/1000,label=rep,alpha=.8,s=45)
w=r[(r.name=='xgboost')&(r.target=='raw')&(r.representation=='original')].iloc[0];ax.annotate('Frozen XGBoost',xy=(w.training_seconds,w.mae_gbp/1000),xytext=(20,16),textcoords='offset points',arrowprops={'arrowstyle':'->'})
ax.set_xscale('log');ax.set_xlabel('Training seconds (log scale; shared PCA fit excluded)');ax.set_ylabel('2021 validation MAE (£ thousands)');ax.set_title('C · Accuracy and training cost');ax.legend();ax.grid(alpha=.2)
fig.savefig(OUT/'efficiency.png',dpi=180);plt.close(fig)
