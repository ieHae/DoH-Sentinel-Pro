"""Export layer-by-layer model structure from the actual packaged Keras checkpoints."""
import json
from pathlib import Path
import tensorflow as tf

APP=Path(__file__).resolve().parents[1]
registry_path=APP/"models"/"registry.json"
registry=json.loads(registry_path.read_text(encoding="utf-8"))

def shape(v):
    try:
        return [None if x is None else int(x) for x in v]
    except Exception:
        return str(v)

def inspect(path):
    model=tf.keras.models.load_model(str(path),compile=False)
    layers=[]
    for layer in model.layers:
        cfg=layer.get_config(); row={"name":layer.name,"type":layer.__class__.__name__}
        for key in ("units","filters","kernel_size","strides","activation","rate","return_sequences","go_backwards","merge_mode"):
            if key in cfg: row[key]=cfg[key]
        try: row["output_shape"]=shape(layer.output_shape)
        except Exception: pass
        layers.append(row)
    return {"input_shape":shape(model.input_shape),"output_shape":shape(model.output_shape),
            "parameters":int(model.count_params()),"layers":layers}

for name,item in registry["models"].items():
    l1=inspect(APP/item["layer1_checkpoint"])
    l2=inspect(APP/item["layer2_checkpoint"])
    item["layer1_architecture"]=l1; item["layer2_architecture"]=l2
    (APP/"models"/"layer1"/name/"architecture.json").write_text(json.dumps(l1,indent=2),encoding="utf-8")
    (APP/"models"/"layer2"/name/"architecture.json").write_text(json.dumps(l2,indent=2),encoding="utf-8")
registry_path.write_text(json.dumps(registry,indent=2),encoding="utf-8")
print("Exported implementation-derived architecture for 10 checkpoints")
