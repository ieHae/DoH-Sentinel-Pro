"""Aggregate phase-3 runs into auditable tables and figures."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
DISPLAY = {"fcn":"FCN", "lstm":"LSTM", "bilstm":"biLSTM", "gru":"GRU", "deeprnn":"deepRNN"}

def render_cm(cm, title, path, labels=("Benign", "Malicious")):
    cm=np.asarray(cm,dtype=float)
    fig,ax=plt.subplots(figsize=(6.4,5.4),constrained_layout=True)
    im=ax.imshow(cm,cmap="Blues");fig.colorbar(im,ax=ax)
    ax.set_xticks([0,1],labels=[f"Pred {labels[0]}",f"Pred {labels[1]}"])
    ax.set_yticks([0,1],labels=[f"Actual {labels[0]}",f"Actual {labels[1]}"])
    for i in range(2):
        for j in range(2):
            s=f"{cm[i,j]:,.1f}" if not float(cm[i,j]).is_integer() else f"{int(cm[i,j]):,}"
            ax.text(j,i,s,ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set_title(title)
    for ext in ("png","svg"):
        fig.savefig(path.with_suffix("."+ext),dpi=300 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)

def unavailable_panel(fig_id, model, n, metrics, path):
    fig,ax=plt.subplots(figsize=(6.4,5.4),constrained_layout=True)
    ax.axis("off")
    ax.text(.5,.77,f"{fig_id}: {model} — Layer 2",ha="center",va="center",fontsize=15,weight="bold")
    ax.text(.5,.57,"Reference confusion-matrix cells are not available\nin the accessible article text.",ha="center",va="center",fontsize=13)
    ax.text(.5,.34,f"Article-stated test size: {n:,}\nReported aggregate Precision / Recall / F1: {metrics}",ha="center",va="center",fontsize=12)
    ax.text(.5,.12,"No confusion-matrix values have been inferred.",ha="center",va="center",fontsize=10,color="darkred")
    for ext in ("png","svg"):
        fig.savefig(path.with_suffix("."+ext),dpi=300 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)

def pipeline_diagram(path):
    fig,ax=plt.subplots(figsize=(15,7));ax.set_xlim(0,15);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,w,h,title,body,color):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.12',
                         linewidth=1.2,edgecolor='#34495e',facecolor=color)
        ax.add_patch(p);ax.text(x+w/2,y+h*.70,title,ha='center',va='center',fontsize=11,weight='bold')
        ax.text(x+w/2,y+h*.35,body,ha='center',va='center',fontsize=9,wrap=True)
    def arrow(x1,y1,x2,y2,label=None):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,linewidth=1.3,color='#34495e'))
        if label:ax.text((x1+x2)/2,(y1+y2)/2+.16,label,ha='center',va='bottom',fontsize=8)
    box(.25,4.45,2.2,1.35,'Layer 1 CSVs','DoH + Non-DoH\noriginal row IDs','#eaf2f8')
    box(3.05,4.45,2.3,1.35,'Layer 1 model','100 epochs; checkpoint\npredict all L1 rows','#e8f8f5')
    box(5.95,4.45,2.5,1.35,'DoH gate + exact join','Keep predicted DoH=0\nmatch all 34 raw predictors','#fcf3cf')
    box(9.05,4.45,2.2,1.35,'Fresh L2 holdout','Stratified 80/20\nnew split after alignment','#e8f8f5')
    box(12.0,5.15,2.5,1.25,'Train partition','Mode / IQR / MinMax\nundersample train only','#eaf2f8')
    box(12.0,3.35,2.5,1.25,'Test partition','Unchanged after split\nno target-size trimming','#eaf2f8')
    box(8.95,1.0,3.4,1.25,'Unmatched L1 false positives','No L2 record/label exists;\nexclude, preserve audit ID','#fdebd0')
    box(12.8,1.0,1.9,1.25,'Fit + validation','3,269/class train;\n20% validation','#f5eef8')
    arrow(2.45,5.12,3.05,5.12)
    arrow(5.35,5.12,5.95,5.12)
    arrow(8.45,5.12,9.05,5.12)
    arrow(7.4,4.45,9.3,2.25,'unmatched predictions')
    arrow(11.25,5.12,12,5.72,'80%')
    arrow(11.25,5.12,12,3.97,'20%')
    arrow(13.25,5.15,13.65,2.25)
    ax.text(7.5,.28,'Protocol reconstruction diagram; the Layer-2 test is split after exact alignment and does not reuse the Layer-1 test partition.',ha='center',fontsize=9,color='#34495e')
    fig.suptitle('DT027 Phase 3 — paper_resplit_80_20 (reconstruction protocol)',fontsize=15,weight='bold')
    for ext in ('png','svg'):fig.savefig(path.with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--l2-dir",type=Path,default=Path("output/phase3/paper_resplit_80_20/table28"))
    ap.add_argument("--output-dir",type=Path,default=Path("output/phase3"))
    args=ap.parse_args(); tables=args.output_dir/"tables"; figs=args.output_dir/"figures"
    tables.mkdir(parents=True,exist_ok=True);figs.mkdir(parents=True,exist_ok=True)
    pipeline_diagram(figs/'paper_resplit_80_20_pipeline')
    json_paths=sorted(args.l2_dir.glob("*/seed_*/metrics.json"))
    rows=[json.loads(p.read_text(encoding="utf-8")) for p in json_paths]
    if not rows: raise SystemExit(f"No phase-3 result JSONs found under {args.l2_dir}")
    flat=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]
    run_df=pd.DataFrame(flat); run_df.to_csv(tables/"phase3_layer2_run_metrics.csv",index=False)
    numeric=[c for c in run_df.select_dtypes(include="number").columns if c not in {"seed","layer1_split_train_rows","layer1_split_test_rows"}]
    agg=run_df.groupby("layer2_model")[numeric].agg(["mean","std"]).reset_index()
    agg.columns=["_".join(str(x) for x in col if x!="") if isinstance(col,tuple) else col for col in agg.columns]
    agg.to_csv(tables/"phase3_layer2_mean_std.csv",index=False)

    # Merge the published per-table metrics with the closest supported
    # reproduction measure. Keep macro and weighted alternatives separate.
    paper=pd.read_csv("reported_results.csv")
    rows_cmp=[]
    base1=pd.read_csv("output/runs_full/metrics_with_training.csv")
    cascade=pd.read_csv("output/cascade_full/metrics.csv")
    for _,r in paper.iterrows():
        model=str(r.model).lower()
        if r.layer==1:
            src=base1[base1.model.eq(model)]
            prefix="train_" if r.phase=="training" else ""
            protocol="phase1_layer1_independent_80_20"
        elif r.phase=="testing":
            src=run_df[run_df.layer2_model.eq(model)]
            prefix=""
            protocol="phase3_paper_resplit_80_20"
        else:
            src=run_df[run_df.layer2_model.eq(model)]
            prefix="fit_" if "fit_precision_macro" in src.columns else "__missing_fit__"
            protocol="phase3_independent_l2_fit_partition" if prefix=="fit_" else "not_computed_for_phase3_primary_batch"
        metric_map={"precision":"precision_macro","recall":"recall_macro","f1":"f1_macro"}
        reproduced={}
        for metric,field in metric_map.items():
            col=prefix+field
            if col in src.columns and len(src): reproduced[metric]=float(src[col].mean())
            else: reproduced[metric]=np.nan
        rows_cmp.append({"paper_table":r.table_id,"layer":r.layer,"model":DISPLAY.get(model,r.model),
            "phase":r.phase,"protocol_used":protocol,"paper_precision":r.precision,"paper_recall":r.recall,"paper_f1":r.f1,
            "reproduced_precision_macro_mean":reproduced["precision"],"reproduced_recall_macro_mean":reproduced["recall"],"reproduced_f1_macro_mean":reproduced["f1"],
            "abs_precision_error_pp":abs(reproduced["precision"]-r.precision)*100 if pd.notna(reproduced["precision"]) else np.nan,
            "abs_recall_error_pp":abs(reproduced["recall"]-r.recall)*100 if pd.notna(reproduced["recall"]) else np.nan,
            "abs_f1_error_pp":abs(reproduced["f1"]-r.f1)*100 if pd.notna(reproduced["f1"]) else np.nan,
            "paper_time_seconds":r.time_seconds,"reproduced_mean_train_seconds":float(src.train_seconds.mean()) if "train_seconds" in src.columns and len(src) else np.nan,
            "reproduction_runs":len(src) if protocol!="not_computed_for_phase3_primary_batch" else 0})
    pd.DataFrame(rows_cmp).to_csv(tables/"paper_table12_15_comparison_phase1_phase3.csv",index=False)

    # Table 1 dataset count reconciliation.
    data_rows=[("Non-DoH",897493,897493),("DoH",269643,269643),
               ("Benign",19801,19807),("Malicious",249836,249836)]
    pd.DataFrame([{"class":n,"paper_count":p,"source_csv_count":s,"source_minus_paper":s-p,
                   "note":"Six benign-row difference in the released CSV" if n=="Benign" else ""}
                  for n,p,s in data_rows]).to_csv(tables/"table1_dataset_counts_reconciliation.csv",index=False)
    arch=pd.read_csv("output/phase2/audits/model_summaries_28/architecture_audit.csv")
    arch.to_csv(tables/"tables2_11_architecture_28_feature.csv",index=False)
    arch26=pd.read_csv("output/phase2/audits/model_summaries_26/architecture_audit.csv")
    arch26.to_csv(tables/"tables2_11_architecture_26_feature.csv",index=False)
    paper.to_csv(tables/"tables12_15_paper_reference.csv",index=False)

    # Phase-3 mean confusion matrices and faithful comparison panels.
    ref_cm=pd.read_csv("reported_confusion_matrices.csv")
    ref_by={str(x.figure_id):x for _,x in ref_cm.iterrows()}
    reported_fig_dir=Path("output/figures")
    for f in reported_fig_dir.glob("reported_figure*.*"):
        shutil.copy2(f,figs/("paper_"+f.name))
    report_test={"fcn":("Figure2",10584,"0.976 / 0.975 / 0.975"),
                 "lstm":("Figure4",3986,"0.924 / 0.922 / 0.918"),
                 "bilstm":("Figure6",3899,"0.990 / 0.990 / 0.990"),
                 "gru":("Figure8",3923,"0.976 / 0.976 / 0.976"),
                 "deeprnn":("Figure10",3996,"0.960 / 0.960 / 0.960")}
    cm_rows=[]
    for model in MODELS:
        mats=[]
        for r in rows:
            if r["layer2_model"]==model:
                mats.append(np.asarray(r["confusion_matrix_labels_0_1"],dtype=float))
        if not mats: continue
        mean_cm=np.mean(mats,axis=0)
        for i in range(2):
            for j in range(2):
                cm_rows.append({"model":model,"actual_class":i,"predicted_class":j,
                                "mean_cell_count_across_seeds":mean_cm[i,j],
                                "seed_count":len(mats)})
        render_cm(mean_cm,f"Phase 3 independent 80/20 L2 — {DISPLAY[model]}, mean over {len(mats)} runs",
                  figs/f"reproduced_phase3_layer2_{model}_mean_cm")
        fig_id,n,metrics=report_test[model]
        if model in ("gru","deeprnn"):
            unavailable_panel(fig_id,DISPLAY[model],n,metrics,figs/f"paper_reference_{fig_id.lower()}_cells_unavailable")
            ref=np.full((2,2),np.nan)
        else:
            ref_row=ref_by[fig_id]
            ref=np.array([[ref_row.class0_to_0,ref_row.class0_to_1],
                          [ref_row.class1_to_0,ref_row.class1_to_1]],dtype=float)
        fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
        for ax,mat,title in ((axs[0],ref,f"Paper {fig_id} reference"),(axs[1],mean_cm,f"Phase 3 mean ({len(mats)} seeds)")):
            if np.isnan(mat).any():
                ax.axis("off");ax.text(.5,.6,"Reference cells unavailable",ha="center",va="center",fontsize=14)
                ax.text(.5,.4,f"Article reports N={n:,}; aggregate metrics={metrics}",ha="center",va="center")
            else:
                im=ax.imshow(mat,cmap="Blues");ax.set_xticks([0,1],labels=["Pred 0","Pred 1"]);ax.set_yticks([0,1],labels=["Actual 0","Actual 1"]);ax.set_title(title)
                for i in range(2):
                    for j in range(2): ax.text(j,i,f"{mat[i,j]:,.0f}",ha="center",va="center",color="white" if mat[i,j]>mat.max()/2 else "black")
        fig.suptitle(f"Layer 2 confusion matrices — {DISPLAY[model]} (reference vs reproduced)")
        for ext in ("png","svg"):fig.savefig(figs/f"comparison_layer2_{model}.{ext}",dpi=300 if ext=="png" else None,bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(cm_rows).to_csv(tables/"phase3_layer2_mean_confusion_cells.csv",index=False)

    # Stage comparison is intentionally labeled by protocol; scores have
    # different test compositions and should not be treated as a single series.
    comp=[]
    for layer,source_name,src,model_col in [
        ("L1","phase1_independent",base1,"model"),
        ("L2","phase1_inherited_cascade",cascade,"layer2_model")]:
        for m in MODELS:
            d=src[src[model_col].eq(m)]
            if len(d): comp.append({"layer":layer,"stage_or_protocol":source_name,"model":m,"runs":len(d),
                "mean_accuracy":d.accuracy.mean(),"mean_f1_macro":d.f1_macro.mean(),
                "mean_f1_weighted":d.f1_weighted.mean(),"mean_test_rows":d.test_rows.mean() if "test_rows" in d else np.nan,
                "epochs_requested_mean":d.epochs_requested.mean() if "epochs_requested" in d else np.nan})
    for m in MODELS:
        d=run_df[run_df.layer2_model.eq(m)]
        if len(d): comp.append({"layer":"L2","stage_or_protocol":"phase3_paper_resplit_80_20","model":m,"runs":len(d),
            "mean_accuracy":d.accuracy.mean(),"mean_f1_macro":d.f1_macro.mean(),"mean_f1_weighted":d.f1_weighted.mean(),
            "mean_test_rows":d.layer2_test_rows.mean(),"epochs_requested_mean":d.epochs_requested.mean()})
    pd.DataFrame(comp).to_csv(tables/"stage1_stage2_stage3_protocol_comparison.csv",index=False)
    print(f"Aggregated {len(rows)} completed phase-3 Layer-2 runs; tables and figures in {args.output_dir}")

if __name__=="__main__": main()
