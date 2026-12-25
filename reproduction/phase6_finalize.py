"""Build the Phase-6 paper-shaped tables, figures, and before/after audit."""
from __future__ import annotations

import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from phase6_tune_l2 import metrics_for


ROOT = Path(__file__).resolve().parent
PAPER_MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
DISPLAY = {"fcn": "FCN", "lstm": "LSTM", "bilstm": "biLSTM", "gru": "GRU", "deeprnn": "deep RNN"}
BASE = ROOT / "output" / "final_reconstruction" / "experiment_results"
PHASE5_L1_ROOT = ROOT / "output" / "phase5" / "layer1_tf241"
PHASE5_L2_ROOT = ROOT / "output" / "phase5" / "paper_test_only_tf241"
REF_METRICS = ROOT / "reported_results.csv"


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def read_records(path: Path) -> list[dict]:
    return pd.read_csv(path).to_dict("records")


def html_page(title: str, rows: list[dict], note: str = "") -> str:
    if not rows:
        return ""
    keys = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(str(k))}</th>" for k in keys)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(k, '')))}</td>" for k in keys) + "</tr>" for row in rows)
    return f'''<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:15px Arial,Helvetica,sans-serif;margin:36px;color:#222}}h1{{font-size:22px;font-weight:500}}p{{max-width:1050px;color:#555;line-height:1.5}}table{{border-collapse:collapse;width:100%;max-width:1100px;border-top:2px solid #222;border-bottom:2px solid #222}}th,td{{padding:9px 12px;text-align:left;border-bottom:1px solid #ccc}}th{{font-weight:600;background:#f3f5f7}}tbody tr:last-child td{{border-bottom:0}}tr:nth-child(even){{background:#fafafa}}</style></head>
<body><h1>{html.escape(title)}</h1><p>{html.escape(note)}</p><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></body></html>'''


def save_table(table_dir: Path, number: int, title: str, rows: list[dict], note: str = ""):
    stem = f"table_{number:02d}_reproduced"
    write_csv(table_dir / f"{stem}.csv", rows)
    (table_dir / f"{stem}.html").write_text(html_page(title, rows, note), encoding="utf-8")


def sec_text(value) -> str:
    seconds = float(value or 0.)
    mins = int(seconds // 60)
    return f"{mins:02d}:{seconds - mins*60:04.1f}"


def figure_matrix(prediction: Path):
    pred = pd.read_csv(prediction)
    y = pred["y_true"].to_numpy(dtype=np.int8)
    p = pred["y_pred"].to_numpy(dtype=np.int8)
    return confusion_matrix(y, p, labels=[0, 1]), metrics_for(y, p)[0], pred


def svg_matrix_paper_style(matrix: np.ndarray, labels: list[str], title: str, path: Path):
    """Render the same blue 2x2 heatmap grammar as the preserved source figures."""
    width, height = 1160, 850
    x0, y0, cell = 200, 130, 340
    maximum = float(matrix.max()) if matrix.size else 1.
    total = int(matrix.sum())

    def color(value: float) -> str:
        t = 0. if maximum <= 0 else max(0., min(1., float(value) / maximum))
        start, end = (247, 251, 255), (8, 48, 107)
        rgb = tuple(int(round(a + (b-a)*t)) for a,b in zip(start,end))
        return "#%02x%02x%02x" % rgb

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111}.title{font-size:32px;font-weight:500}.axis{font-size:29px}.tick{font-size:27px}.cell{font-size:34px}</style>',
           f'<text class="title" x="580" y="55" text-anchor="middle">{html.escape(title)}</text>',
           '<text class="axis" x="580" y="105" text-anchor="middle">Predicted class</text>',
           '<text class="axis" x="42" y="470" text-anchor="middle" transform="rotate(-90 42 470)">Actual class</text>']
    for j, label in enumerate(labels):
        out.append(f'<text class="tick" x="{x0+(j+.5)*cell}" y="124" text-anchor="middle">{html.escape(label)}</text>')
        out.append(f'<text class="tick" x="{x0-18}" y="{y0+(j+.5)*cell+9}" text-anchor="end">{html.escape(label)}</text>')
    for i in range(2):
        for j in range(2):
            value = int(matrix[i,j]); fill = color(value)
            ink = "#fff" if value > maximum*.52 else "#111"
            x,y=x0+j*cell,y0+i*cell
            out.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="white" stroke-width="1"/>')
            out.append(f'<text class="cell" x="{x+cell/2}" y="{y+cell/2+8}" text-anchor="middle" style="fill:{ink}">{value:,}</text>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{2*cell}" height="{2*cell}" fill="none" stroke="#111" stroke-width="2"/>')
    barx,bary,barw,barh=925,55,26,750
    for k in range(100):
        v=maximum*(1.-k/99.)
        out.append(f'<rect x="{barx}" y="{bary+k*barh/100:.2f}" width="{barw}" height="{barh/100+1:.2f}" fill="{color(v)}"/>')
    for tick in range(6):
        fraction=tick/5.
        value=int(round(maximum*fraction))
        yy=bary+barh*(1.-fraction)
        out.append(f'<line x1="{barx+barw}" y1="{yy:.1f}" x2="{barx+barw+8}" y2="{yy:.1f}" stroke="#111"/>')
        out.append(f'<text class="tick" x="{barx+barw+14}" y="{yy+9:.1f}">{value:,}</text>')
    out.append('</svg>')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(out),encoding="utf-8")


def main():
    import argparse
    global BASE, PHASE5_L1_ROOT, PHASE5_L2_ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase6-dir", type=Path, default=ROOT / "output" / "phase6_l2_tuning")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output" / "phase6_l2_tuning" / "publication_reconstruction")
    ap.add_argument("--baseline-results-dir", type=Path, default=BASE,
                    help="Phase 1-5 result bundle supplying tables 1-13 and model selection metadata.")
    ap.add_argument("--baseline-l1-root", type=Path, default=PHASE5_L1_ROOT)
    ap.add_argument("--baseline-l2-root", type=Path, default=PHASE5_L2_ROOT)
    args = ap.parse_args()
    phase6, out = args.phase6_dir.resolve(), args.output_dir.resolve()
    BASE = args.baseline_results_dir.resolve()
    PHASE5_L1_ROOT = args.baseline_l1_root.resolve()
    PHASE5_L2_ROOT = args.baseline_l2_root.resolve()
    tables, figures, comparison = out / "tables", out / "figures", out / "comparison"
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True); comparison.mkdir(parents=True, exist_ok=True)
    tuned = {r["model"]: r for r in read_records(phase6 / "tables" / "optimized_layer2_fixed_test.csv")}
    baseline_l2 = {r["model"]: r for r in read_records(phase6 / "tables" / "baseline_layer2_seed1_fixed_test.csv")}
    val_selection = read_records(phase6 / "tables" / "selected_configurations.csv")
    val_by_model = {r["model"]: r for r in val_selection}
    five_seed_summary_path = phase6 / "tables" / "five_seed_test_metrics_mean_std.csv"
    five_seed_summary = pd.read_csv(five_seed_summary_path).set_index("model") if five_seed_summary_path.is_file() else None

    # Tables 1-11 and Layer-1 Tables 12-13 are unchanged from the preserved
    # baseline run, copied into this versioned Phase-6 package.
    for number in range(1, 14):
        source = BASE / "tables" / f"table_{number:02d}_reproduced.csv"
        shutil.copy2(source, tables / source.name)
        rows = pd.read_csv(source).to_dict("records")
        title = f"Table {number}: reproduced results"
        note = "Generated from CSV-derived model artifacts; see metric definition audit and run manifest."
        (tables / source.with_suffix(".html").name).write_text(html_page(title, rows, note), encoding="utf-8")

    # Obtain same-test baseline rows for BiLSTM and ensure Phase-6 matrices all
    # use predictions, not reference cell values.
    baseline_all, tuned_all = [], []
    reference = pd.read_csv(REF_METRICS)
    paper_test = {r["model"].lower().replace(" ", ""): r for r in reference.to_dict("records")
                  if int(r["layer"]) == 2 and r["phase"].lower() == "testing"}
    layer2_training_rows, layer2_testing_rows = [], []
    l2_prediction_for_fig = {}
    for model in PAPER_MODELS:
        if model in tuned:
            new = tuned[model]
            new_train = json.loads(new["train_metrics"])
            optimized_prediction = phase6 / "selected" / model / "test_predictions.csv"
            best_seed = int(new["train_seed"]) if "train_seed" in new else 0
            # The output CSV row uses validation-selected fresh checkpoint metrics.
            train_sec = 0.
            details = {"model": model, "Rows": int(new["rows"]),
                       "Precision (macro)": f"{float(new['precision_macro']):.3f}",
                       "Recall (macro)": f"{float(new['recall_macro']):.3f}",
                       "f1-score (macro)": f"{float(new['f1_macro']):.3f}",
                       "Time": sec_text(new.get("train_seconds"))}
            layer2_testing_rows.append({"Models": DISPLAY[model], **details})
            train_obj = {"accuracy": new_train.get("accuracy"),
                         "precision_macro": new_train.get("precision_macro"),
                         "recall_macro": new_train.get("recall_macro"),
                         "f1_macro": new_train.get("f1_macro")}
            layer2_training_rows.append({"Models": DISPLAY[model], "Precision (macro)": f"{train_obj['precision_macro']:.3f}",
                                         "Recall (macro)": f"{train_obj['recall_macro']:.3f}",
                                         "f1-score (macro)": f"{train_obj['f1_macro']:.3f}",
                                         "Time": sec_text(new.get("train_seconds"))})
            l2_prediction_for_fig[model] = (optimized_prediction, f"validation-tuned, fixed test; trial {new['selected_trial']}")
            after_record = {k: new.get(k) for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                            "precision_weighted", "recall_weighted", "f1_weighted", "precision_binary_class0",
                            "recall_binary_class0", "f1_binary_class0", "precision_binary_class1",
                            "recall_binary_class1", "f1_binary_class1", "TN", "FP", "FN", "TP", "rows")}
            after_record["model"] = model
            after_record["status"] = "optimized"
            tuned_all.append(after_record)
            before_record = {k: baseline_l2[model].get(k) for k in after_record if k not in ("model", "status")}
            before_record["model"] = model
            before_record["status"] = "baseline Phase 5, fixed test"
            baseline_all.append(before_record)
        else:
            # The previously strong BiLSTM is deliberately not retuned. Use
            # its validation-selected Phase-5 run and report it as unchanged.
            val_runs = pd.read_csv(BASE / "tables" / "validation_model_selection.csv")
            candidates = val_runs[(val_runs.layer == 2) & (val_runs.model == model)].sort_values("best_val_loss")
            seed = int(candidates.iloc[0]["seed"])
            pred_path = PHASE5_L2_ROOT / model / f"seed_{seed}" / "predictions.csv"
            cm, metric, _ = figure_matrix(pred_path)
            layer2_testing_rows.append({"Models": DISPLAY[model], "Precision (macro)": f"{metric['precision_macro']:.3f}",
                                        "Recall (macro)": f"{metric['recall_macro']:.3f}",
                                        "f1-score (macro)": f"{metric['f1_macro']:.3f}", "Time": "baseline; unchanged"})
            # Keep existing Phase-5 training metric values from reproduced Table 14.
            base_t14 = pd.read_csv(BASE / "tables" / "table_14_reproduced.csv")
            bi = base_t14[base_t14["Model"].str.lower().str.replace(" ", "") == "bilstm"].iloc[0]
            layer2_training_rows.append({"Models": DISPLAY[model], "Precision (macro)": bi["precision_macro"],
                                         "Recall (macro)": bi["recall_macro"], "f1-score (macro)": bi["f1_macro"],
                                         "Time": "baseline; unchanged"})
            l2_prediction_for_fig[model] = (pred_path, f"baseline; validation-selected seed {seed}")
            record = {**metric, "model": model, "status": "unchanged baseline"}
            tuned_all.append(record); baseline_all.append(dict(record, status="baseline Phase 5"))

    if five_seed_summary is not None:
        # Tables report five-run means from actual predictions; figures keep an
        # actual integer confusion matrix from a validation-ranked run.
        run_details = {}
        for model in PAPER_MODELS:
            details = [json.loads(p.read_text(encoding="utf-8"))
                       for p in sorted((phase6 / model).glob("seed_*/metrics.json"))]
            if len(details) != 5:
                raise ValueError(f"Expected exactly five seed metric files for {model}; got {len(details)}")
            run_details[model] = details
        for row in layer2_training_rows:
            model = next(m for m, display in DISPLAY.items() if display == row["Models"])
            fit_metrics = [item["fit_metrics"] for item in run_details[model]]
            for src, dest in (("precision_macro", "Precision (macro)"), ("recall_macro", "Recall (macro)"),
                              ("f1_macro", "f1-score (macro)")):
                row[dest] = f"{np.mean([m[src] for m in fit_metrics]):.3f}"
            row["Time"] = sec_text(np.mean([item["train_seconds"] for item in run_details[model]]))
        for row in layer2_testing_rows:
            model = next(m for m, display in DISPLAY.items() if display == row["Models"])
            summary = five_seed_summary.loc[model]
            row["Rows"] = int(summary["test_rows"])
            row["Precision (macro)"] = f"{float(summary['precision_macro_mean']):.3f}"
            row["Recall (macro)"] = f"{float(summary['recall_macro_mean']):.3f}"
            row["f1-score (macro)"] = f"{float(summary['f1_macro_mean']):.3f}"
            row["Time"] = sec_text(np.mean([item["train_seconds"] for item in run_details[model]]))
        for row in tuned_all:
            model = row["model"]
            if model not in five_seed_summary.index:
                continue
            summary = five_seed_summary.loc[model]
            for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                           "precision_weighted", "recall_weighted", "f1_weighted",
                           "precision_binary_class0", "recall_binary_class0", "f1_binary_class0",
                           "precision_binary_class1", "recall_binary_class1", "f1_binary_class1"):
                row[metric] = float(summary[metric + "_mean"])
            row["rows"] = int(summary["test_rows"])
            row["seed_count"] = 5

    save_table(tables, 14, "Table 14. Layer 2 training model results",
               layer2_training_rows, "Precision, Recall, and F1 are macro averages over labels 0 and 1. Five-run means are computed from actual fit predictions.")
    save_table(tables, 15, "Table 15. Layer 2 testing model results",
               layer2_testing_rows, "Metrics are five-run means of fresh predictions on fixed test IDs. Confusion figures show an actual validation-selected seed matrix.")
    write_csv(comparison / "layer2_before_after_metrics.csv", baseline_all + tuned_all)

    # Full comparison table: same-definition before/after deltas, with article
    # values shown separately and explicitly marked not directly comparable.
    comp_rows = []
    for model in PAPER_MODELS:
        base_row = next(r for r in baseline_all if r["model"] == model)
        after_row = next(r for r in tuned_all if r["model"] == model)
        paper_row = paper_test[model]
        for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                       "precision_weighted", "recall_weighted", "f1_weighted",
                       "precision_binary_class0", "recall_binary_class0", "f1_binary_class0",
                       "precision_binary_class1", "recall_binary_class1", "f1_binary_class1"):
            is_macro = metric.endswith("_macro")
            paper_key = metric.replace("_macro", "").replace("_weighted", "")
            comp_rows.append({"layer": 2, "model": model, "metric_definition": metric,
                              "baseline_fixed_test": base_row.get(metric), "optimized_fixed_test": after_row.get(metric),
                              "change_optimized_minus_baseline": (after_row.get(metric) - base_row.get(metric)
                                                                  if base_row.get(metric) is not None and after_row.get(metric) is not None else 0.0),
                              "paper_reported_value": paper_row.get(paper_key) if is_macro else "",
                              "paper_aggregation_specified": False,
                              "paper_direct_delta": "not computed: article omits positive label/averaging and reports mean of five runs",
                              "same_test_rows_before_after": True if model in tuned else "same baseline prediction"})
    write_csv(comparison / "before_after_paper_metrics.csv", comp_rows)

    # Figure order is article order, alternating layers within each model.
    l1_model_run = pd.read_csv(BASE / "tables" / "validation_model_selection.csv")
    figure_meta = []
    for idx, model in enumerate(PAPER_MODELS):
        best_l1 = l1_model_run[(l1_model_run.layer == 1) & (l1_model_run.model == model)].sort_values("best_val_loss").iloc[0]
        l1_seed = int(best_l1.seed)
        l1_pred = PHASE5_L1_ROOT / model / f"seed_{l1_seed}" / "predictions.csv"
        for layer, prediction, note in ((1, l1_pred, f"baseline validation-selected seed {l1_seed}"),
                                        (2, l2_prediction_for_fig[model][0], l2_prediction_for_fig[model][1])):
            figure_no = idx * 2 + layer
            cm, metric, frame = figure_matrix(prediction)
            labels = ["DoH", "non-DoH"] if layer == 1 else ["Benign", "Malicious"]
            title = f"Figure {figure_no} — {DISPLAY[model]}, layer {layer}"
            svg = figures / f"figure_{figure_no:02d}_{model}_layer{layer}.svg"
            svg_matrix_paper_style(cm, labels, title, svg)
            figure_meta.append({"figure": figure_no, "layer": layer, "model": model,
                                "prediction_source": str(prediction), "test_rows": int(cm.sum()),
                                "TN": int(cm[0,0]), "FP": int(cm[0,1]), "FN": int(cm[1,0]), "TP": int(cm[1,1]),
                                "accuracy": metric["accuracy"], "precision_macro": metric["precision_macro"],
                                "recall_macro": metric["recall_macro"], "f1_macro": metric["f1_macro"],
                                "display_note": note})
    write_csv(comparison / "figure_data_manifest.csv", figure_meta)

    # Provide a browseable all-tables page while preserving editable per-table CSV/HTML.
    section = ["<!doctype html><html><head><meta charset='utf-8'><title>DT027 Phase 6 tables</title>",
               "<style>body{font:14px Arial;margin:28px;color:#222}section{margin:36px 0}table{border-collapse:collapse;width:100%;max-width:1100px;border-top:2px solid #222;border-bottom:2px solid #222}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #ccc}th{background:#f3f5f7}</style></head><body><h1>DT027: reproduced Tables 1–15</h1>"]
    for n in range(1, 16):
        page = (tables / f"table_{n:02d}_reproduced.html").read_text(encoding="utf-8")
        start = page.find("<h1>"); table_start = page.find("<table>"); table_end = page.find("</table>") + 8
        section.append(f"<section>{page[start:page.find('</p>',start)+4]}{page[table_start:table_end]}</section>")
    section.append("</body></html>")
    (out / "all_tables.html").write_text("".join(section), encoding="utf-8")

    metric_audit = pd.read_csv(phase6 / "tables" / "paper_metric_definition_audit.csv").iloc[0].to_dict()
    report = ["# DT027 Phase 6: Layer-2 validation tuning", "",
              "This final package preserves the Phase 1-5 baseline and adds CSV-trained, validation-selected Layer-2 confirmation runs for FCN, LSTM, BiLSTM, GRU and deepRNN. Each architecture has five predeclared seeds on its unchanged Phase-5 seed-1 test IDs; each run saves and reloads its best validation-loss checkpoint. All displayed reproduced metrics are calculated from saved predictions.", "",
              "## Selection and metric definition", "",
              "Hyperparameters are chosen by validation macro-F1; ties use lower validation loss. Preprocessing and resampling are fit only on the fit partition. ModelCheckpoint saves the lowest-validation-loss weights, EarlyStopping restores them, and the pipeline reloads that checkpoint before validation/test inference. Test prediction is performed only after trial selection.", "",
              f"The article defines Precision/Recall/F1 conceptually and says it averages five runs, but does not specify the positive label or class averaging. Its table values are therefore shown as reference values without a direct macro/weighted/binary delta. See `tables/paper_metric_definition_audit.csv` and `comparison/before_after_paper_metrics.csv`.", "",
              "## Output inventory", "",
              "- `tables/table_01_reproduced.csv` through `table_15_reproduced.csv` and matching HTML pages.",
              "- `figures/figure_01_...svg` through `figure_10_...svg`, in the article's original alternating Layer 1/Layer 2 order.",
              "- `tables/baseline_layer2_seed1_fixed_test.csv` and `optimized_layer2_fixed_test.csv` contain metrics recomputed from the respective predictions.",
              "- `comparison/before_after_paper_metrics.csv` provides same-definition baseline-vs-tuned deltas plus non-comparable paper values.",
              "- `comparison/figure_data_manifest.csv` records every plotted matrix and metric.",
              "- `../run_manifest.json` records data hashes, tuning mode, fixed-test assertions, and selected configurations.", ""]
    (out / "FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Built Phase-6 publication package: 15 tables, 10 figures; {out}")


if __name__ == "__main__":
    main()
