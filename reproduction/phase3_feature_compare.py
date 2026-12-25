"""Compare the fully run 26- and 28-feature configurations in selected models."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    out=Path('output/phase3/tables');out.mkdir(parents=True,exist_ok=True)
    figdir=Path('output/phase3/figures');figdir.mkdir(parents=True,exist_ok=True)
    l1_28=pd.read_csv('output/runs_full/metrics.csv')
    # Phase-1 contains separate table28 and prose26 runs. Never let CSV row
    # order decide which architecture is used as the 28-feature reference.
    if 'features' in l1_28.columns:
        l1_28=l1_28[l1_28.features.eq('table28')].copy()
    l1_26_path=Path('output/phase3/feature_comparison/prose26/metrics.csv')
    l2_28_path=Path('output/phase3/paper_resplit_80_20/table28/metrics.csv')
    l2_26_path=Path('output/phase3/feature_comparison/prose26/layer2/metrics.csv')
    l1_26=pd.read_csv(l1_26_path) if l1_26_path.exists() else pd.DataFrame()
    l2_28=pd.read_csv(l2_28_path) if l2_28_path.exists() else pd.DataFrame()
    l2_26=pd.read_csv(l2_26_path) if l2_26_path.exists() else pd.DataFrame()
    selected=['fcn','bilstm','gru']; rows=[]
    for layer,a,b,modelcol in [('L1',l1_28,l1_26,'model'),('L2',l2_28,l2_26,'layer2_model')]:
      for m in selected:
        da=a[a[modelcol].eq(m)] if len(a) and modelcol in a else pd.DataFrame()
        db=b[b[modelcol].eq(m)] if len(b) and modelcol in b else pd.DataFrame()
        for seed in range(1,6):
          ra=da[da.seed.eq(seed)] if len(da) and 'seed' in da else pd.DataFrame()
          rb=db[db.seed.eq(seed)] if len(db) and 'seed' in db else pd.DataFrame()
          if not len(ra) and not len(rb): continue
          r={'layer':layer,'model':m,'seed':seed,'feature_28_run_exists':len(ra)>0,'feature_26_run_exists':len(rb)>0}
          for featureset,df in [('28',ra),('26',rb)]:
            if len(df):
              x=df.iloc[0]
              for key in ('accuracy','precision_macro','recall_macro','f1_macro','precision_weighted','recall_weighted','f1_weighted','test_rows','layer2_test_rows','test_seconds','train_seconds','layer2_rows_after_exact_prediction_gate'):
                if key in df.columns:r[f'{featureset}_{key}']=x[key]
          for metric in ('accuracy','precision_macro','recall_macro','f1_macro','precision_weighted','recall_weighted','f1_weighted'):
            k28,k26=f'28_{metric}',f'26_{metric}'
            if k28 in r and k26 in r:r[f'delta_26_minus_28_{metric}']=float(r[k26])-float(r[k28])
          rows.append(r)
    frame=pd.DataFrame(rows);frame.to_csv(out/'feature_26_vs_28_selected_models_by_seed.csv',index=False)
    if len(frame):
      metrics=('f1_macro','accuracy')
      summaries=[]
      for (layer,model),group in frame.groupby(['layer','model']):
        for metric in metrics:
          for f in ('26','28'):
            col=f'{f}_{metric}'
            if col in group and group[col].notna().any():
              summaries.append({'layer':layer,'model':model,'features':f,'metric':metric,'runs':int(group[col].notna().sum()),'mean':group[col].mean(),'std':group[col].std()})
          delta=f'delta_26_minus_28_{metric}'
          if delta in group and group[delta].notna().any():
            summaries.append({'layer':layer,'model':model,'features':'26_minus_28','metric':metric,'runs':int(group[delta].notna().sum()),'mean':group[delta].mean(),'std':group[delta].std()})
      pd.DataFrame(summaries).to_csv(out/'feature_26_vs_28_selected_models_summary.csv',index=False)
      # Compact scientific comparison: each bar is the five-run mean, test split
      # protocol is separately recorded in the CSV and report.
      for layer in frame.layer.unique():
        subset=frame[frame.layer.eq(layer)]
        means=subset.groupby('model')[[c for c in ('28_f1_macro','26_f1_macro') if c in subset]].mean()
        if len(means):
          ax=means.plot(kind='bar',figsize=(8,5),color=['#4C78A8','#F58518'])
          ax.set_ylabel('Macro F1 (five-run mean)');ax.set_xlabel('Model');ax.set_title(f'{layer}: 26 vs 28 selected features')
          ax.legend(['28 features','26 features'],loc='upper right')
          ax.set_ylim(0,1.05)
          ax.grid(axis='y',alpha=.25)
          plt.tight_layout()
          plt.savefig(figdir/f'feature_comparison_{layer.lower()}_26_vs_28.png',dpi=300)
          plt.close()
    print(f'Feature comparison rows saved: {len(frame)}')

if __name__=='__main__': main()
