"""Recompute all metric conventions and quantify gaps to paper Tables 12-15."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from phase2_audit import metrics_from_cm


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-dir',type=Path,default=Path(__file__).parent)
    ap.add_argument('--output-dir',type=Path,default=Path('output/phase2/tables'))
    a=ap.parse_args(); root=a.project_dir; a.output_dir.mkdir(parents=True,exist_ok=True)
    definitions=['macro','weighted','micro','class0','class1']
    metrics=['precision','recall','f1']
    runs=[]
    for p in sorted((root/'output/runs_full').glob('layer*/**/metrics.json')):
        d=json.loads(p.read_text(encoding='utf-8'))
        for phase,field in [('testing','confusion_matrix_labels_0_1'),('training','train_confusion_matrix_labels_0_1')]:
            if not d.get(field): continue
            vals=metrics_from_cm(np.asarray(d[field],dtype=int))
            for avg in definitions:
                for m in metrics:
                    val=vals.get(f'{m}_{avg}')
                    if val is not None:
                        runs.append({'layer':int(d['layer']),'model':d['model'].lower(),'seed':int(d['seed']),
                                     'phase':phase,'averaging':avg,'metric':m,'value':val,
                                     'samples':int(np.asarray(d[field]).sum()),'source_run':str(p.relative_to(root))})
    run_df=pd.DataFrame(runs)
    run_df.to_csv(a.output_dir/'baseline_metric_definitions_by_run.csv',index=False)
    reports=pd.read_csv(root/'reported_results.csv')
    rows=[]
    for _,ref in reports.iterrows():
        subset=run_df[(run_df.layer==ref.layer)&(run_df.model==ref.model.lower())&(run_df.phase==ref.phase)]
        for avg in definitions:
            for m in metrics:
                vals=subset[(subset.averaging==avg)&(subset.metric==m)].value
                observed=float(vals.mean()) if len(vals) else np.nan
                target=float(ref[m]); delta=observed-target if np.isfinite(observed) else np.nan
                rows.append({'table_id':ref.table_id,'layer':ref.layer,'model':ref.model,
                  'phase':ref.phase,'metric':m,'metric_definition':avg,'reported':target,
                  'observed_mean_5runs':observed,'observed_sd_5runs':float(vals.std(ddof=1)) if len(vals)>1 else np.nan,
                  'runs':int(len(vals)),'absolute_error':abs(delta) if np.isfinite(delta) else np.nan,
                  'signed_error':delta,'absolute_error_percentage_points':100*abs(delta) if np.isfinite(delta) else np.nan,
                  'signed_error_percentage_points':100*delta if np.isfinite(delta) else np.nan,
                  'relative_error_percent':100*abs(delta)/abs(target) if np.isfinite(delta) and target else np.nan,
                  'rounds_to_same_3dp':bool(round(observed,3)==round(target,3)) if np.isfinite(observed) else False})
    cmp=pd.DataFrame(rows); cmp.to_csv(a.output_dir/'baseline_all_metric_comparisons.csv',index=False)
    summary=(cmp.groupby(['metric_definition','phase','layer'],as_index=False)
             .agg(metric_cells=('absolute_error','count'),MAE=('absolute_error','mean'),
                  MAE_percentage_points=('absolute_error_percentage_points','mean'),
                  mean_relative_error_percent=('relative_error_percent','mean'),
                  matches_3dp=('rounds_to_same_3dp','sum')))
    summary.to_csv(a.output_dir/'baseline_metric_error_summary.csv',index=False)
    print(f"Wrote {len(run_df)} per-run definitions, {len(cmp)} comparisons")

if __name__=='__main__': main()
