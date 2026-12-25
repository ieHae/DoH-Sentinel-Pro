"""Assemble the verified active runs into output/BEST_RECONSTRUCTION."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
ACTIVE = OUT / "active_reconstruction"
BASELINE = OUT / "final_audit_branch" / "FINAL"
DEST = OUT / "BEST_RECONSTRUCTION"


def sha256(p: Path):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def safe_replace_generated_destination():
    expected_parent=OUT.resolve()
    if DEST.exists():
        if DEST.resolve().parent != expected_parent or DEST.name != "BEST_RECONSTRUCTION":
            raise RuntimeError(f"Refusing to replace unexpected destination: {DEST}")
        marker=DEST/"BEST_RECONSTRUCTION_MANIFEST.json"
        if not marker.exists():
            raise RuntimeError("Destination exists without this builder's marker; preserving it.")
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)


def draw_cm(path: Path, title: str, labels: list[str], cm: np.ndarray):
    # Native SVG keeps the paper's Matplotlib-like Blues heatmap styling while
    # avoiding an extra plotting dependency in the pinned TF 2.4.1 runtime.
    width,height=1160,850; x0,y0,cell=200,130,340; barx,bary,barw,barh=925,55,26,750
    vmax=max(1,int(cm.max()))
    def color(value):
        t=max(0.,min(1.,float(value)/vmax))
        a=(247,251,255); b=(8,48,107)
        rgb=tuple(round(a[i]+(b[i]-a[i])*t) for i in range(3))
        return "#%02x%02x%02x"%rgb
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="48" text-anchor="middle" font-family="Arial,sans-serif" font-size="32">{html.escape(title)}</text>',
           f'<text x="{x0+cell}" y="112" text-anchor="middle" font-family="Arial,sans-serif" font-size="29">Predicted class</text>',
           f'<text transform="translate(48 {y0+cell}) rotate(-90)" text-anchor="middle" font-family="Arial,sans-serif" font-size="29">Actual class</text>']
    for j,label in enumerate(labels):
        parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0-18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="23">{html.escape(label)}</text>')
    for i,label in enumerate(labels):
        parts.append(f'<text x="{x0-20}" y="{y0+i*cell+cell/2+8}" text-anchor="end" font-family="Arial,sans-serif" font-size="23">{html.escape(label)}</text>')
    for i in range(2):
        for j in range(2):
            value=int(cm[i,j]); x=x0+j*cell; y=y0+i*cell
            ink="white" if value>vmax*.52 else "black"
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color(value)}" stroke="white" stroke-width="1"/>')
            parts.append(f'<text x="{x+cell/2}" y="{y+cell/2+11}" text-anchor="middle" font-family="Arial,sans-serif" font-size="34" fill="{ink}">{value:,}</text>')
    for k in range(100):
        v=vmax*(1-k/99.)
        parts.append(f'<rect x="{barx}" y="{bary+k*barh/100:.2f}" width="{barw}" height="{barh/100+1:.2f}" fill="{color(v)}"/>')
    parts.append(f'<rect x="{barx}" y="{bary}" width="{barw}" height="{barh}" fill="none" stroke="black"/>')
    for tick in range(6):
        fraction=tick/5.; val=round(vmax*fraction); yy=bary+barh*(1-fraction)
        parts.append(f'<line x1="{barx+barw}" y1="{yy:.2f}" x2="{barx+barw+8}" y2="{yy:.2f}" stroke="black"/>')
        parts.append(f'<text x="{barx+barw+18}" y="{yy+8:.2f}" font-family="Arial,sans-serif" font-size="21">{val:,}</text>')
    parts.extend(['<rect x="200" y="130" width="680" height="680" fill="none" stroke="black" stroke-width="1.5"/>','</svg>'])
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text("\n".join(parts),encoding="utf-8")


def main():
    acceptance=json.loads((ACTIVE/"ACCEPTANCE.json").read_text(encoding="utf-8"))
    if acceptance.get("status") != "passed" or len(acceptance.get("models",{})) != 5:
        raise RuntimeError("Active reconstruction has not passed all five-model acceptance checks.")
    safe_replace_generated_destination()
    # The earlier package is copied in full, retaining both source-paper
    # references and the accepted Phase 1-6 reproduced artifacts.
    shutil.copytree(BASELINE,DEST/"paper_reference_and_phase1_6_baseline")
    shutil.copytree(ACTIVE,DEST/"experiment")
    (DEST/"tables").mkdir(); (DEST/"figures").mkdir(); (DEST/"active_figures").mkdir()
    for i in range(1,16):
        src=BASELINE/"reproduced"/"tables"/f"table_{i:02d}_reproduced.csv"
        html_src=BASELINE/"reproduced"/"tables"/f"table_{i:02d}_reproduced.html"
        shutil.copy2(src,DEST/"tables"/src.name); shutil.copy2(html_src,DEST/"tables"/html_src.name)
    for i in range(1,11):
        for suffix in ("png","svg"):
            src=BASELINE/"reproduced"/"figures"/f"figure_{i:02d}_" 
            matches=list((BASELINE/"reproduced"/"figures").glob(f"figure_{i:02d}_*.{suffix}"))
            if matches: shutil.copy2(matches[0],DEST/"figures"/matches[0].name)
    shutil.copy2(BASELINE/"system_diagram.svg",DEST/"system_diagram.svg")
    selections=pd.read_csv(ACTIVE/"tables"/"selected_by_validation.csv",encoding="utf-8-sig")
    tests=pd.read_csv(ACTIVE/"tables"/"locked_test_results.csv",encoding="utf-8-sig")
    comparison=[]; active_tables=[]; figure_rows=[]
    reference=pd.read_csv(ROOT/"reported_results.csv")
    ref_l2=reference[(reference.table_id=="Table15") & (reference.layer==2)]
    for r in tests.to_dict("records"):
        model=r["model"]
        paper=ref_l2[ref_l2.model.str.lower()==model.lower()]
        paper_row=paper.iloc[0].to_dict() if len(paper) else {}
        selected=selections[selections.model==model].iloc[0]
        row={"model":model,"protocol":r["protocol"],"feature_set":r["selected_feature_set"],
             "configuration":r["selected_config"],"test_N":int(r["test_rows"]),
             "test_accuracy":float(r["test_accuracy"]),
             "test_precision_macro":float(r["test_precision_macro"]),
             "test_recall_macro":float(r["test_recall_macro"]),"test_f1_macro":float(r["test_f1_macro"]),
             "test_precision_class0":float(r["test_precision_binary_class0"]),
             "test_recall_class0":float(r["test_recall_binary_class0"]),
             "test_f1_class0":float(r["test_f1_binary_class0"]),
             "test_precision_class1":float(r["test_precision_binary_class1"]),
             "test_recall_class1":float(r["test_recall_binary_class1"]),
             "test_f1_class1":float(r["test_f1_binary_class1"]),
             "test_confusion_matrix_0_1":r["test_confusion_matrix"],
             "validation_macro_precision":float(selected["val_precision_macro"]),
             "validation_macro_recall":float(selected["val_recall_macro"]),
             "validation_macro_f1":float(selected["val_f1_macro"]),
             "test_ids_sha256":r["test_ids_sha256"],
             "published_Table15_precision":paper_row.get("precision"),
             "published_Table15_recall":paper_row.get("recall"),
             "published_Table15_f1":paper_row.get("f1"),
             "published_metric_definition":"paper does not specify averaging/positive-class convention in Table 15",
             "direct_metric_comparison_allowed":False,
             "test_used_for_selection":False}
        active_tables.append(row)
        comparison.append(row)
        predpath=Path(r["test_prediction_csv"])
        if not predpath.is_absolute(): predpath=ROOT/predpath
        pred=pd.read_csv(predpath,encoding="utf-8-sig")
        cm=pd.crosstab(pd.Categorical(pred.y_true,categories=[0,1]),
                       pd.Categorical(pred.y_pred,categories=[0,1])).to_numpy()
        labels=["Benign","Malicious"]
        fig_id={"fcn":2,"lstm":4,"bilstm":6,"gru":8,"deeprnn":10}[model]
        img=DEST/"active_figures"/f"figure_{fig_id:02d}_{model}_layer2_active.svg"
        draw_cm(img,f"Figure {fig_id} — {model.upper()}, layer 2 (active reconstruction)",labels,cm)
        figure_rows.append({"figure":fig_id,"layer":2,"model":model,"TN":int(cm[0,0]),
                            "FP":int(cm[0,1]),"FN":int(cm[1,0]),"TP":int(cm[1,1])})
        # Export source prediction-derived matrix values in a compact per-model CSV.
        pd.DataFrame(cm,index=labels,columns=labels).to_csv(
            DEST/"active_figures"/f"figure_{fig_id:02d}_{model}_layer2_active_data.csv",encoding="utf-8-sig")
    (DEST/"active_figures"/"comparison").mkdir(parents=True,exist_ok=True)
    pd.DataFrame(figure_rows).to_csv(DEST/"active_figures"/"comparison"/"figure_data_manifest.csv",index=False,encoding="utf-8-sig")
    active_csv=DEST/"tables"/"active_layer2_metrics.csv"
    pd.DataFrame(active_tables).to_csv(active_csv,index=False,encoding="utf-8-sig")
    pd.DataFrame(comparison).to_csv(DEST/"tables"/"paper_vs_active_layer2.csv",index=False,encoding="utf-8-sig")

    source_files=["active_reconstruction.py","active_refit_selected.py","verify_active_reconstruction.py",
                  "package_best_reconstruction.py","refresh_best_manifest.py","phase6_render_png.ps1",
                  "models.py","preprocess.py","audit_dataset.py"]
    (DEST/"source").mkdir()
    for f in source_files: shutil.copy2(ROOT/f,DEST/"source"/f)
    (DEST/"RUN_RECONSTRUCTION.ps1").write_text(
        (ROOT/"run_active_reconstruction.ps1").read_text(encoding="utf-8-sig"),encoding="utf-8")
    (DEST/"README.md").write_text('''# DT027 Best Reconstruction\n\nThis package contains the preserved paper-reference and Phase 1–6 baseline, plus a fresh active reconstruction from the released CSV files.\n\n## Result status\n\n- Technical run: all five Layer-2 classifiers trained, validation-selected, checkpointed, and evaluated on locked test row IDs.\n- Author exact reproduction: not verified. FCN uses the identity-preserving Phase-5 Layer-1 holdout cohort. RNNs use a separate, count-supported alternative: full Layer-2 benign rows plus malicious undersample without replacement, then a fixed stratified 10% test split.\n- Reported-vs-active metrics are shown side by side. Table 15 does not define averaging/positive class, so the package does not declare a direct metric match.\n- No test labels, predictions, IDs, or seeds were changed to match the article.\n\n## Re-run\n\nRun `RUN_RECONSTRUCTION.ps1` from the project root. The script resumes completed candidate trials, refits validation winners with best-validation-loss checkpoints, verifies the saved predictions and manifests, and rebuilds this directory. CSVs are expected at `D:\\ANTOAN\\CSVs\\CSVs\\Total_CSVs`.\n\n## Contents\n\n- `tables/`: reproduced Tables 1–15, active Layer-2 metrics, and published-vs-active comparison.\n- `figures/`: the ten reproduced paper-layout figures from the preserved Phase 1–6 package.\n- `active_figures/`: Layer-2 confusion matrices redrawn from the new saved predictions.\n- `experiment/`: locked split manifests, trial registry, validation/test predictions, checkpoints, scaler/preprocessing data, acceptance audit and logs.\n- `paper_reference_and_phase1_6_baseline/`: untouched copy of the prior accepted package.\n- `source/`: complete rerunnable pipeline and architecture/preprocessing modules.\n''',encoding="utf-8")
    # A compact standalone dashboard uses only measured outputs and retained artifacts.
    card_html=[]
    for r in active_tables:
        model=r["model"]
        fig_id={"fcn":2,"lstm":4,"bilstm":6,"gru":8,"deeprnn":10}[model]
        card_html.append(f'''<section class="card"><h2>{html.escape(model.upper())} · Layer 2</h2>
<p><b>N test:</b> {r['test_N']:,} · <b>Accuracy:</b> {r['test_accuracy']:.4f} · <b>Macro F1:</b> {r['test_f1_macro']:.4f}</p>
<p><b>Features:</b> {r['feature_set']} · <b>Protocol:</b> {r['protocol']}</p>
<img src="active_figures/figures/figure_{fig_id:02d}_{model}_layer2.png" alt="{model} layer 2 confusion matrix">
<p class="small">P/R/F1 shown as macro averages calculated from saved predictions; paper Table 15 averaging is unspecified.</p></section>''')
    html_doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DT027 Best Reconstruction</title><style>body{font:16px system-ui,sans-serif;background:#f4f7fb;color:#17212b;margin:0}header{background:#123b68;color:white;padding:28px 5vw}main{max-width:1200px;margin:25px auto;padding:0 20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}.card{background:white;padding:18px;border-radius:10px;box-shadow:0 2px 10px #0001}.card img{width:100%;height:auto}.small{font-size:13px;color:#596674}.status{padding:12px;background:#fff4d6;border-left:4px solid #d99500}table{border-collapse:collapse;width:100%;background:#fff}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><header><h1>DT027 · Best Reconstruction</h1><p>CSV → identity-safe cohorts → validation-selected models → locked-test predictions</p></header><main><p class="status"><b>Technical reconstruction complete.</b> Exact author reproduction remains unverified. The RNN cohort is an evidence-supported alternative, separate from the FCN cohort.</p><h2>Active Layer 2 results</h2><p>All values are computed from saved test predictions; selection uses validation only.</p><div class="grid">'''+"".join(card_html)+'''</div><h2>Tables and artifacts</h2><ul><li><a href="tables/active_layer2_metrics.csv">Active Layer-2 metrics and protocol comparison</a></li><li><a href="tables/paper_vs_active_layer2.csv">Published vs active side-by-side values</a> (no direct metric deltas because Table 15 averaging is unspecified)</li><li><a href="paper_reference_and_phase1_6_baseline/index.html">Prior paper-layout package</a></li><li><a href="experiment/ACCEPTANCE.json">Prediction/identity acceptance audit</a></li><li><a href="system_diagram.svg">System diagram</a></li></ul><p>Tables 1–15 and Figures 1–10 are in the respective directories. Every active confusion matrix is regenerated from its CSV prediction file.</p></main></html>'''
    (DEST/"index.html").write_text(html_doc,encoding="utf-8")
    files=[p for p in DEST.rglob("*") if p.is_file() and p.name!="BEST_RECONSTRUCTION_MANIFEST.json"]
    manifest={"built_utc":datetime.now(timezone.utc).isoformat(),"status":"technical_reconstruction_verified_exact_author_reproduction_not_verified",
              "test_selection_policy":"fixed manifests; validation selects; test metrics descriptive only",
              "models":active_tables,"file_count":len(files),"files_sha256":{str(p.relative_to(DEST)):sha256(p) for p in files}}
    (DEST/"BEST_RECONSTRUCTION_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"destination":str(DEST),"files":len(files)+1,"active_models":len(active_tables),"status":manifest["status"]},indent=2))


if __name__=="__main__": main()
