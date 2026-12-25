"""Check packaged Layer-1 preprocessing against the saved Phase 5 prediction cohort."""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parent
sys.path.insert(0,str(ROOT))
from preprocess import read_layer, prepare_split

DATA=Path(os.environ.get("DT027_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data" / "Total_CSVs")))
NAME="bilstm"; SEED=1; SAMPLE=512
meta,numeric,features=read_layer(DATA,1,"table28")
_,test,_=prepare_split(meta,numeric,features,SEED,balance="undersample",test_size=.2,
                       test_balance="none",train_target_per_class=161796)
source=ROOT/"output"/"phase5"/"layer1_tf241"/NAME/"seed_1"
pred=pd.read_csv(source/"predictions.csv",nrows=SAMPLE)
lookup=pd.DataFrame({"row_id":test.ids,"position":np.arange(len(test.ids))}).set_index("row_id")
positions=lookup.loc[pred.row_id,"position"].to_numpy()
expected_x=test.x[positions]
state=json.loads((APP/"models"/"layer1"/NAME/"preprocessing.json").read_text(encoding="utf-8"))
raw_positions=meta.reset_index().set_index("_row_id").loc[pred.row_id,"index"].to_numpy()
x=numeric.iloc[raw_positions][features].replace([np.inf,-np.inf],np.nan)
x=x.fillna(pd.Series(state["fill_values"]))
x=x.clip(lower=pd.Series(state["clip_lower"]),upper=pd.Series(state["clip_upper"]),axis="columns")
x=x.to_numpy(dtype=np.float32)
x=(x-np.asarray(state["scaler_min"],np.float32))*np.asarray(state["scaler_scale"],np.float32)
x=np.clip(x,0,1).astype(np.float32)
feature_error=float(np.max(np.abs(x-expected_x)))
model=tf.keras.models.load_model(str(APP/"models"/"layer1"/NAME/"model.keras"),compile=False)
prob=model.predict(x.reshape((-1,1,x.shape[1])),batch_size=SAMPLE,verbose=0)
saved=pred[["p_class0","p_class1"]].to_numpy(dtype=np.float32)
probability_error=float(np.max(np.abs(prob-saved)))
labels_equal=bool(np.array_equal(prob.argmax(axis=1),pred.y_pred.to_numpy()))
result={"model":NAME,"rows_checked":SAMPLE,"feature_transform_max_abs_difference":feature_error,
        "probability_max_abs_difference":probability_error,"predicted_labels_identical":labels_equal,
        "pass":feature_error<1e-6 and probability_error<1e-5 and labels_equal}
(APP/"ACCEPTANCE_ALIGNMENT.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
if not result["pass"]: raise SystemExit(1)
