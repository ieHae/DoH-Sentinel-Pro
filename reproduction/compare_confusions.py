"""Cell-by-cell descriptive comparison of reproduced vs published matrices."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--reported",type=Path,default=Path("reported_confusion_matrices.csv"))
    ap.add_argument("--runs-dir",type=Path,default=Path("output/runs_full"))
    ap.add_argument("--output",type=Path,default=Path("output/confusion_comparison.csv"))
    args=ap.parse_args(); refs=pd.read_csv(args.reported); rows=[]
    for _,r in refs.iterrows():
        for model_dir in (args.runs_dir/f"layer{int(r.layer)}"/r.model.lower()).glob("seed_*"):
            metrics_path=model_dir/"metrics.json"
            if not metrics_path.exists(): continue
            result=json.loads(metrics_path.read_text(encoding="utf-8"))
            actual=result["confusion_matrix_labels_0_1"]
            actual_total=sum(sum(row) for row in actual)
            reported=[r.class0_to_0,r.class0_to_1,r.class1_to_0,r.class1_to_1]
            complete=all(pd.notna(v) for v in reported)
            actual_cells=[actual[0][0],actual[0][1],actual[1][0],actual[1][1]]
            fields=["class0_to_0","class0_to_1","class1_to_0","class1_to_1"]
            for field,a in zip(fields,actual_cells):
                reference=pd.to_numeric(pd.Series([getattr(r,field)]),errors="coerce").iloc[0]
                rows.append({"figure_id":r.figure_id,"layer":r.layer,"model":r.model,
                    "seed":result["seed"],"cell":field,"reported_count":reference if pd.notna(reference) else None,
                    "actual_count":int(a),"absolute_cell_difference":abs(int(a)-int(reference)) if pd.notna(reference) else None,
                    "status":"descriptive_only_test_sets_not_identity_matched" if pd.notna(reference) else "reported_cell_not_available"})
            ref_total=sum(int(v) for v in reported) if complete else None
            rows.append({"figure_id":r.figure_id,"layer":r.layer,"model":r.model,"seed":result["seed"],
                "cell":"matrix_total","reported_count":ref_total,"actual_count":actual_total,
                "absolute_cell_difference":abs(actual_total-ref_total) if ref_total is not None else None,
                "status":"descriptive_only_test_sets_not_identity_matched" if complete else "reported_cell_not_available"})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
    print(f"Wrote confusion cell comparisons: {args.output}")
if __name__=="__main__":main()
