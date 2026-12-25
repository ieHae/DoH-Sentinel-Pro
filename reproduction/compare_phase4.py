"""Generate transparent Reproduced-vs-Reference comparisons for Phase 4."""
from pathlib import Path
import json
import pandas as pd


def main():
    root=Path('output/phase4')
    ref=pd.read_csv(root/'2023_reference_confusions.csv')
    metrics_ref=pd.read_csv(root/'2023_reference_metrics.csv')
    reproduced=[]
    for branch in ('paper_test_only_resplit','paper_test_only_resplit_tf241','paper_test_only_resplit_tf241_hypothesis21'):
      for p in (root/branch).glob('*/seed_*/metrics.json'):
        m=json.loads(p.read_text(encoding='utf-8'))
        r=ref[(ref.model==m['model']) & (ref.layer==2)].iloc[0]
        published_total=r.cell_total if pd.notna(r.cell_total) else r.paper_stated_total
        ref_metric=metrics_ref.query("model == @m['model'] and layer == 2 and split == 'test'").iloc[0]
        reproduced.append({'model':m['model'],'seed':m['seed'],'reference_test_n':published_total,
          'reproduced_test_n':m['confusion_matrix_total'],'test_n_difference':m['confusion_matrix_total']-published_total,
          'l1_test_prediction_n':m.get('l1_test_prediction_rows'),'l2_exact_gated_candidate_n':m.get('layer2_candidate_rows'),
          'unmatchable_l1_non_doh_false_positives':m.get('l1_test_non_doh_false_positives_unmatchable'),
          'reference_cm':[[r.actual0_pred0,r.actual0_pred1],[r.actual1_pred0,r.actual1_pred1]],
          'reproduced_cm':m['confusion_matrix_0_1'],'reference_f1_macro':ref_metric.f1,
          'reproduced_f1_macro':m['f1_macro'],'protocol':'paper_test_only_resplit','branch':branch,
          'runtime_versions':m.get('runtime_versions')})
    out=root/'comparison_2023_test_only.json'
    out.write_text(json.dumps(reproduced,indent=2,default=str),encoding='utf-8')
    print(f'wrote {out} ({len(reproduced)} runs)')

if __name__=='__main__':main()
