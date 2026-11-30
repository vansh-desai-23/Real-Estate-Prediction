"""Render report figures from compact saved results; no model execution."""
from pathlib import Path
import json,os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atlas-report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
for name in ('Carlito-Regular.ttf','Carlito-Bold.ttf'):font_manager.fontManager.addfont(str(ROOT/'docs/report_fonts'/name))
plt.rcParams.update({'font.family':'Carlito','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220,'figure.facecolor':'white'})
def save(fig,path):fig.savefig(ROOT/path,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8.6,3.5),layout='constrained')
for ax,name,col,label in zip(axes,['raw_price_histogram','log_price_histogram'],['price_bin','log10_bin'],['Sale price (£ millions)','log10(sale price in £)']):
 r=pd.read_csv(ROOT/f'reports/phase3/{name}.csv');x=r[col]/1e6 if col=='price_bin' else r[col];ax.bar(x,r.sales/1000,width=.024 if col=='price_bin' else .045,color='#286a78');ax.set_xlabel(label);ax.set_ylabel('Sales (thousands)');ax.tick_params(labelsize=11)
save(fig,'reports/phase3/figures/price_distributions.png')
if (ROOT/'reports/phase3/postcode_map.csv').exists():
    r=pd.read_csv(ROOT/'reports/phase3/postcode_map.csv');fig,ax=plt.subplots(figsize=(6.2,7.1),layout='constrained')
    im=ax.scatter(r.longitude,r.latitude,c=r.median_price,s=1,cmap='viridis',norm=LogNorm(vmin=75000,vmax=1500000),rasterized=True);ax.set_aspect(1/np.cos(np.deg2rad(53)));ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');fig.colorbar(im,ax=ax,shrink=.7,label='Median sale price (£)',extend='both');save(fig,'reports/phase3/figures/postcode_price_map.png')
else:
    assert (ROOT/'reports/phase3/figures/postcode_price_map.png').exists(), 'Missing saved map figure'
    print('Retaining bundled postcode map; its original aggregate CSV is excluded from this package.')
families=['ridge','tree','forest','adaboost','gradient_boosting','xgboost','lightgbm','catboost'];labels=['Ridge','Decision Tree','Random Forest','AdaBoost','Gradient Boosting','XGBoost','LightGBM','CatBoost'];groups=['location','property','epc','history','time']
a=json.loads((ROOT/'reports/phase6/ablation_plot_source.json').read_text());x=json.loads((ROOT/'reports/phase6/permutation_plot_source.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,6.8),layout='constrained')
for ax,values,title in [(axes[0],[[a[m+'_'+g]['mae_gbp']-a[m+'_none']['mae_gbp'] for g in groups] for m in families],'A. Remove and refit'),(axes[1],[[next(v for k,v in x.items() if k.startswith('train/original/'+m+'-'))['groups'][g]['mean_mae_increase_gbp'] for g in groups] for m in families],'F. Permute fitted inputs')]:
 values=np.array(values)/1000;bound=np.max(abs(values));im=ax.imshow(values,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto');ax.set_xticks(range(5),['Location','Property','EPC','History','Time'],rotation=40,ha='right',fontsize=15);ax.set_yticks(range(8),labels,fontsize=15);ax.set_title(title,fontsize=17)
 for i in range(8):
  for j in range(5):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=14,color='white' if abs(values[i,j])>bound*.55 else 'black')
 fig.colorbar(im,ax=ax,orientation='horizontal',pad=.12,label='MAE increase (£ thousands)',shrink=.85)
save(fig,'reports/phase7/feature_analysis.png')
r=pd.read_csv(ROOT/'reports/phase5/benchmark.csv');r=r[~r.name.isin(['median','neighbourhood','ols'])];fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
for rep,rows in r.groupby('representation'):ax.scatter(rows.training_seconds,rows.mae_gbp/1000,label='Original' if rep=='original' else 'PCA',s=40)
w=r[(r.name=='xgboost')&(r.target=='raw')&(r.representation=='original')].iloc[0];ax.annotate('Frozen XGBoost',xy=(w.training_seconds,w.mae_gbp/1000),xytext=(15,18),textcoords='offset points',arrowprops={'arrowstyle':'->'},fontsize=11);ax.set_xscale('log');ax.set_xlabel('Fit time (seconds, log scale; shared PCA fit excluded)');ax.set_ylabel('Validation MAE (£ thousands)');ax.legend();ax.grid(alpha=.2);save(fig,'reports/phase7/efficiency.png')
r=pd.read_csv(ROOT/'reports/phase6/winner_shap_top10.csv');labels={'prior_log_price':'Prior local log-price','epc_total_floor_area':'Floor area','latitude':'Latitude','epc_lighting_cost_potential':'Potential lighting cost','propertytype=d':'Detached indicator','county_frequency':'County frequency','towncity_frequency':'Town/city frequency','time_years':'Time trend','longitude':'Longitude','prior_count':'Prior local sale count'}
fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained');ax.barh([labels.get(k,k) for k in r.encoded_feature][::-1],r.mean_absolute_shap_gbp.to_numpy()[::-1]/1000,color='#286a78');ax.set_xlabel('Mean absolute TreeSHAP contribution (£ thousands)');save(fig,'reports/phase6/winner_shap.png')
r=pd.read_csv(ROOT/'reports/phase6/floor_area_pdp.csv');fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained');ax.plot(r.floor_area_m2,r.mean_prediction_gbp/1000,marker='o',color='#286a78');ax.set_xlabel('Floor area (m²)');ax.set_ylabel('Mean predicted price (£ thousands)');ax.grid(alpha=.2);save(fig,'reports/phase6/floor_area_pdp.png')
print('Six figure files regenerated from saved aggregates.')
