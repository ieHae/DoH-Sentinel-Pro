"""Write the actual runtime/toolchain used for current reproduction runs."""
from __future__ import annotations
import json, os, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn, tensorflow as tf

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--output",type=Path,default=Path("output/environment_actual.json")); args=ap.parse_args()
    data={"python":sys.version,"python_executable":sys.executable,"platform":platform.platform(),
      "processor":platform.processor(),"tensorflow":tf.__version__,"pandas":pd.__version__,
      "numpy":np.__version__,"scikit_learn":sklearn.__version__,
      "tensorflow_gpus":[{"name":d.name,"device_type":d.device_type} for d in tf.config.list_physical_devices("GPU")],
      "tensorflow_cpus":[d.name for d in tf.config.list_physical_devices("CPU")],
      "CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES"),
      "PIP_NO_INDEX":os.environ.get("PIP_NO_INDEX"),
      "note":"This is the local runtime. The authors report TF 2.4.1, pandas 1.1.5 and scikit-learn 0.24.1; see environment.yml for a separate pinned environment."}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(f"Saved {args.output.resolve()}")
if __name__=="__main__":main()
