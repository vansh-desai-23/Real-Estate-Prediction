"""Summarize saved predictions/explanations without fitting models.

Run from the full project with --project-root pointing to its original data/run assets.
Only anonymous examples and aggregate results are written to the submission.
"""
import argparse,csv,json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True,help='Phase 6 directory, relative to project-root or absolute')
    args=parser.parse_args();root=args.project_root.resolve();out=args.output_root.resolve()/'reports/phase6';out.mkdir(parents=True,exist_ok=True)
    run=(root/args.run).resolve()
    required=[run/'train_original_xgboost-raw-0_test.npz',run/'train_original_xgboost-raw-0_geographic.npz',args.output_root/'website_files/data/features.parquet',run/'explain.json',run/'intervals_test.npz',run/'intervals_geographic.npz',root/'data/phase4/features.parquet']
    for p in required:
        if not p.exists():parser.error(f'Missing original analysis input: {p}. This command requires original run assets; it is not needed to launch the demo or read the included report.')
    def write(name,rows):
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tails=[];examples=[];counts=[]
    for split in ('test','geographic'):
        a=np.load(run/f'train_original_xgboost-raw-0_{split}.npz');y,p=a['actual'],a['predicted']
        for label,q in [('Bottom 5%',.05),('Top 5%',.95)]:
            cutoff=float(np.quantile(y,q,method='linear'));mask=y<=cutoff if q<.5 else y>=cutoff
            tails.append(dict(holdout=split,price_group=label,cutoff_gbp=cutoff,sales=int(mask.sum()),mae_gbp=float(np.mean(abs(y[mask]-p[mask]))),rule='actual <= cutoff' if q<.5 else 'actual >= cutoff'))
        a=np.load(run/f'intervals_{split}.npz')
        for flag in ('above_model_interval','below_model_interval','within_interval'):
            mask=a['flag']==flag
            counts.append(dict(holdout=split,period=2023,flag=flag,sales=int(mask.sum())))
            if flag!='within_interval':
                # Deterministic example, not a claim of representativeness or an extreme ranking.
                ix=np.flatnonzero(mask);i=ix[np.argmin(a['transactionid'][ix])]
                examples.append(dict(holdout=split,period=2023,observed_gbp=float(a['actual'][i]),predicted_gbp=float(a['predicted'][i]),signed_residual_gbp=float(a['predicted'][i]-a['actual'][i]),lower_gbp=float(a['lower'][i]),upper_gbp=float(a['upper'][i]),flag=flag))
    previous=pd.read_csv(root/'reports/phase6/price_percentile_errors.csv')
    pd.testing.assert_frame_equal(previous,pd.DataFrame(tails),check_dtype=False,rtol=1e-12)
    write('price_percentile_errors.csv',tails);write('unusual_sale_examples.csv',examples);write('unusual_sale_counts.csv',counts)
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        con.read_parquet(str(root/'data/phase4/features.parquet')).create_view('features')
        a=np.load(run/'train_original_xgboost-raw-0_test.npz')
        pred=pd.DataFrame({'transactionid':a['transactionid'],'actual':a['actual'],'predicted':a['predicted']});con.register('predictions',pred)
        grouped=con.execute('''WITH training AS (SELECT DISTINCT property_group FROM features WHERE split='train'), joined AS (
          SELECT p.*,f.property_group,t.property_group IS NOT NULL AS seen FROM predictions p
          JOIN features f USING(transactionid) LEFT JOIN training t ON f.property_group=t.property_group)
          SELECT CASE WHEN seen THEN 'Previously seen property' ELSE 'Previously unseen property' END AS property_status,
          count(*) AS sales,count(DISTINCT property_group) AS property_groups,avg(abs(predicted-actual)) AS mae_gbp
          FROM joined GROUP BY seen ORDER BY seen DESC''').fetchdf()
        assert int(grouped.sales.sum())==120814
        assert int(grouped.iloc[0].property_groups)==33880
        grouped.to_csv(out/'seen_property_errors.csv',index=False)
        bundle_rows=con.execute('SELECT count(*) FROM read_parquet(?)',[str(args.output_root/'website_files/data/features.parquet')]).fetchone()[0]
        search=con.execute("SELECT count(*) FROM read_parquet(?) WHERE epc_total_floor_area BETWEEN 10 AND 1000 AND epc_number_habitable_rooms BETWEEN 1 AND 30 AND split IN ('test','geographic') AND year(sale_date) BETWEEN 2022 AND 2023 AND propertytype IN ('D','S','T','F')",[str(args.output_root/'website_files/data/features.parquet')]).fetchone()[0]
    explain=json.loads((run/'explain.json').read_text());pre=json.loads((root/'data/phase4/preprocessing.json').read_text())['fields']['epc_total_floor_area']
    shap=sorted(explain['mean_abs_shap'].items(),key=lambda x:x[1],reverse=True)[:10]
    write('winner_shap_top10.csv',[{'encoded_feature':k,'mean_absolute_shap_gbp':v} for k,v in shap])
    pdp=explain['pdp']['epc_total_floor_area'];x=np.array(pdp['encoded_grid'])*pre['scale']+pre['median'];y=np.array(pdp['mean_prediction_gbp'])
    write('floor_area_pdp.csv',[{'floor_area_m2':a,'mean_prediction_gbp':b} for a,b in zip(x,y)])
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    labels={'prior_log_price':'Prior local log-price','epc_total_floor_area':'Floor area','latitude':'Latitude','epc_lighting_cost_potential':'Potential lighting cost','propertytype=d':'Detached indicator','county_frequency':'County frequency','towncity_frequency':'Town/city frequency','time_years':'Time trend','longitude':'Longitude','prior_count':'Prior local sale count'}
    fig,ax=plt.subplots(figsize=(8,4.3));ax.barh([labels.get(k,k) for k,v in shap][::-1],[v/1000 for k,v in shap][::-1],color='#16877e');ax.set_xlabel('Mean absolute TreeSHAP contribution (£ thousands)');fig.tight_layout();fig.savefig(out/'winner_shap.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5));ax.plot(x,y/1000,marker='o',color='#16877e');ax.set_xlabel('Floor area (m²)');ax.set_ylabel('Mean predicted price (£ thousands)');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'floor_area_pdp.png');plt.close(fig)
    manifest=json.loads((root/'runs/phase5/1e9965a91cdf6c52/manifest.json').read_text())
    evidence={'searchable_rows':search,'bundle_rows':bundle_rows,'percentile_rows_independently_recomputed':4,'seen_property_source':'Original phase4 features joined by transaction ID to saved temporal predictions','interval_example_rule':'First transaction ID per above/below flag and holdout; identifiers omitted; 2023 only','explanation_source':'runs/phase6/4bc096eda246/explain.json','pdp_decoding':{'median':pre['median'],'scale':pre['scale'],'formula':'floor_area_m2 = encoded_grid * scale + median'},'training_threads':manifest['config']['threads'],'hardware_specification':'Not recorded in the original run manifest','timing':'Single-run time.monotonic wall time; batched predictions, not browser latency'}
    (out/'submission_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2));print(grouped.to_string(index=False))
if __name__=='__main__':main()
