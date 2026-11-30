"""Render standalone Phase 3 figures from aggregated audit tables."""
import csv
import os
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'reports/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

OUT=ROOT/'reports/phase3'
FIG=OUT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'figure.facecolor':'#f8fafc','axes.facecolor':'#ffffff','axes.spines.top':False,
 'axes.spines.right':False,'font.size':10,'axes.titlesize':13,'savefig.dpi':160})


def read(name):
    with (OUT/f'{name}.csv').open() as f:return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/f'{name}.png',bbox_inches='tight')
    plt.close(fig)


def main():
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,name,x,label in [(axs[0],'raw_price_histogram','price_bin','Price (£; last bin includes £2m+)'),
                            (axs[1],'log_price_histogram','log10_bin','log10(price in £)')]:
        r=read(name);xs=[float(t[x]) for t in r];ys=[int(t['sales']) for t in r]
        ax.bar(xs,ys,width=24000 if x=='price_bin' else .045,color='#087e8b')
        ax.set_xlabel(label);ax.set_ylabel('Transactions')
    fig.suptitle('Price distributions · retained sales, 2008–2024')
    save(fig,'price_distributions')
    r=read('monthly');dates=[date.fromisoformat(t['month']) for t in r]
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True,layout='constrained')
    axs[0].plot(dates,[float(t['median_price']) for t in r],color='#087e8b')
    axs[0].set_ylabel('Median price (£)')
    axs[1].plot(dates,[int(t['sales']) for t in r],color='#7851a9');axs[1].set_ylabel('Transactions')
    for ax in axs:ax.axvspan(date(2024,1,1),date(2024,12,31),alpha=.12,color='#e88b30')
    fig.suptitle('Monthly price and volume · 2024 is incomplete')
    save(fig,'monthly_trends')
    r=read('seasonality');x=np.array([int(t['month']) for t in r]);y=np.array([float(t['adjusted_log_deviation']) for t in r])
    trend=np.polyfit(x-6.5,y,1);residual=y-np.polyval(trend,x-6.5)
    with (OUT/'seasonality_detrended.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['month','within_cell_percent','detrended_percent','linear_log_change_per_month'])
        for i in range(12):w.writerow([int(x[i]),100*np.expm1(y[i]),100*np.expm1(residual[i]),trend[0]])
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    ax.plot(x,100*np.expm1(y),marker='o',label='District/type/year adjustment')
    ax.plot(x,100*np.expm1(residual),marker='o',label='Also remove pooled linear month trend')
    ax.axhline(0,color='gray',lw=.8);ax.set_xticks(x,['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
    ax.set_ylabel('Deviation (%)');ax.set_title('Month patterns · balanced cells, 2011–2023');ax.legend(fontsize=9)
    save(fig,'seasonality')
    all_r=read('correlations');names=list(dict.fromkeys(t[k] for t in all_r for k in ['left','right']))
    matrix=np.eye(len(names))
    for t in all_r:
        i,j=names.index(t['left']),names.index(t['right']);matrix[i,j]=matrix[j,i]=float(t['pearson_r'])
    labels=[n.removeprefix('epc_').replace('_',' ') for n in names]
    fig,ax=plt.subplots(figsize=(11,9),layout='constrained');im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(names)),labels,rotation=60,ha='right',fontsize=8)
    ax.set_yticks(range(len(names)),labels,fontsize=8);ax.set_title('Numeric feature correlations · pairwise complete records')
    fig.colorbar(im,ax=ax,shrink=.65,label='Pearson correlation');save(fig,'correlations')
    fields=['epc_total_floor_area','epc_number_habitable_rooms','epc_construction_age_band','epc_floor_height',
            'epc_photo_supply','epc_flat_storey_count','epc_floor_energy_eff','epc_low_energy_fixed_light_count']
    r=read('missingness_by_year');vals=np.array([[float(t[n]) for t in r] for n in fields])
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');im=ax.imshow(vals,vmin=0,vmax=100,cmap='magma',aspect='auto')
    ax.set_xticks(range(len(r)),[t['segment'] for t in r],rotation=45)
    ax.set_yticks(range(len(fields)),[n.removeprefix('epc_').replace('_',' ') for n in fields],fontsize=9)
    ax.set_title('Missingness changes with time');fig.colorbar(im,ax=ax,label='Missing (%)');save(fig,'missingness')
    r=read('postcode_map')
    lon=np.array([float(t['longitude']) for t in r]);lat=np.array([float(t['latitude']) for t in r])
    prices=np.array([float(t['median_price']) for t in r])
    fig,ax=plt.subplots(figsize=(8,10),layout='constrained')
    im=ax.scatter(lon,lat,c=prices,s=.7,cmap='viridis',norm=LogNorm(vmin=75000,vmax=1500000),rasterized=True)
    ax.set_aspect(1/np.cos(np.deg2rad(53)));ax.set_xlabel('Longitude');ax.set_ylabel('Latitude')
    ax.set_title('Postcode median sale prices · 2021–2023\nPostcode representative coordinates')
    fig.colorbar(im,ax=ax,shrink=.65,label='Median price (£), logarithmic colour scale',extend='both')
    save(fig,'postcode_price_map')
    r=read('spatial_density')
    fig,ax=plt.subplots(figsize=(8,10),layout='constrained')
    im=ax.scatter([float(t['longitude']) for t in r],[float(t['latitude']) for t in r],
      c=[int(t['sales']) for t in r],s=3,cmap='magma',norm=LogNorm(),rasterized=True)
    ax.set_aspect(1/np.cos(np.deg2rad(53)));ax.set_xlabel('Longitude');ax.set_ylabel('Latitude')
    ax.set_title('Sale density · 2008–2024\nPostcodes aggregated to 0.01° cells')
    fig.colorbar(im,ax=ax,shrink=.65,label='Transactions per cell');save(fig,'spatial_density')
    print('Saved seven figures',flush=True)


if __name__=='__main__':main()
