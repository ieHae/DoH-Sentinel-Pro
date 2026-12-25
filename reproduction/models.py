"""Model reconstructions from Tables 2–11 of the 2023 paper."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (Activation, Bidirectional, Dense, Dropout,
                                     GRU, LSTM, SimpleRNN)


def build_model(name: str, layer: int, n_features: int = 28,
                legacy_tf241_rnn_defaults: bool = False) -> tf.keras.Model:
    """Build the architecture implied by table shapes/parameter counts.

    Layer widths and recurrent return-sequence flags are recoverable from the
    published counts. Activations, dropout probabilities and optimizer options
    are not reported. Explicit defaults are recorded in the report.
    """
    legacy_rnn = ({"activation": "tanh", "recurrent_activation": "hard_sigmoid",
                   "kernel_initializer": "glorot_uniform",
                   "recurrent_initializer": "orthogonal"}
                  if legacy_tf241_rnn_defaults else {})
    if name == "fcn":
        model = Sequential([tf.keras.Input((n_features,)),
                            Dense(30, activation="relu", name="hidden1"),
                            Dropout(0.5, name="dropout1"),
                            Dense(30, activation="relu", name="hidden2"),
                            Dense(2, activation="softmax", name="output")], name=f"fcn_l{layer}")
    elif name == "lstm":
        units = 20 if layer == 1 else 30
        model = Sequential([tf.keras.Input((1, n_features)),
                            LSTM(units, name="lstm" if layer == 1 else "lstm1", **legacy_rnn),
                            Dropout(0.5, name="dropout" if layer == 1 else "dropout2"),
                            Dense(units, activation="relu", name="dense" if layer == 1 else "dense2"),
                            Dropout(0.5, name="dropout1" if layer == 1 else "dropout3"),
                            Dense(2, activation="softmax", name="dense1" if layer == 1 else "dense3")], name=f"lstm_l{layer}")
    elif name == "bilstm":
        model = Sequential(name=f"bilstm_l{layer}")
        model.add(tf.keras.Input((1, n_features)))
        model.add(Bidirectional(LSTM(30, return_sequences=True, **legacy_rnn), name="bidirectional"))
        if layer == 1:
            model.add(Dropout(0.5, name="dropout2"))
        model.add(Bidirectional(LSTM(30, **legacy_rnn), name="bidirectional1"))
        model.add(Dense(2, name="dense" if layer == 1 else "dense1"))
        model.add(Activation("softmax", name="activation" if layer == 1 else "activation1"))
    elif name == "gru":
        model = Sequential(name=f"gru_l{layer}")
        model.add(tf.keras.Input((1, n_features)))
        gru_extra = dict(legacy_rnn)
        if legacy_tf241_rnn_defaults:
            # TF 2.4.1 defaulted reset_after=False. The paper's 5,400/5,580
            # parameter counts require reset_after=True, so this is explicit.
            gru_extra["reset_after"] = True
        model.add(GRU(30, return_sequences=True, name="gru" if layer == 1 else "gru2", **gru_extra))
        model.add(Dropout(0.5, name="dropout"))
        model.add(GRU(30, name="gru1" if layer == 1 else "gru3", **gru_extra))
        model.add(Dropout(0.5, name="dropout1"))
        model.add(Dense(2, activation="softmax", name="dense" if layer == 1 else "dense1"))
    elif name == "deeprnn":
        units = 30 if layer == 1 else 20
        model = Sequential([tf.keras.Input((1, n_features)),
                            SimpleRNN(units, return_sequences=True, name="simplernn" if layer == 1 else "simplernn3"),
                            SimpleRNN(units, name="simplernn1" if layer == 1 else "simplernn4"),
                            Dense(2, activation="softmax", name="simplernn2" if layer == 1 else "simplernn5")], name=f"deeprnn_l{layer}")
    else:
        raise ValueError(name)
    # Compile options are not stated by the paper; these are recorded assumptions.
    optimizer = (tf.keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9,
                 beta_2=0.999, epsilon=1e-7, amsgrad=False)
                 if legacy_tf241_rnn_defaults else tf.keras.optimizers.Adam())
    model.compile(optimizer=optimizer,
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


PUBLISHED_PARAMS = {
    ("fcn", 1): 1862, ("fcn", 2): 1862,
    ("lstm", 1): 4382, ("lstm", 2): 8072,
    ("bilstm", 1): 36122, ("bilstm", 2): 36122,
    ("gru", 1): 11042, ("gru", 2): 11042,
    ("deeprnn", 1): 3666, ("deeprnn", 2): 1846,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("output/model_summaries"))
    ap.add_argument("--features", type=int, choices=[26, 28], default=28)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("fcn", "lstm", "bilstm", "gru", "deeprnn"):
        for layer in (1, 2):
            model = build_model(name, layer, args.features)
            path = args.output_dir / f"{name}_layer{layer}_summary.txt"
            with path.open("w", encoding="utf-8") as out:
                model.summary(print_fn=lambda line: out.write(line + "\n"))
            observed = int(model.count_params())
            expected = PUBLISHED_PARAMS[(name, layer)] if args.features == 28 else None
            rows.append({"model": name, "layer": layer, "input_features": args.features,
                         "input_shape": str(model.input_shape), "parameters_observed": observed,
                         "parameters_paper_table": expected,
                         "parameter_count_matches": (observed == expected) if expected is not None else "not_applicable_26_feature_interpretation",
                         "summary_file": path.name})
            print(f"{name} layer{layer}: {observed} params; paper={expected}")
    with (args.output_dir / "architecture_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
