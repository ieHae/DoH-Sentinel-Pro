"""Source-grounded protocol details for the authors' 2021 APSIPA paper.

The paper does not publish the model layer diagram or GridSearch candidate
space. This module preserves the published final hyperparameters while making
the missing architecture/search choices explicit in experiment metadata.
"""
from __future__ import annotations

PUBLISHED_2021 = {
    ("lstm", 1): {"batch_size": 20, "epochs": 100, "optimizer": "adam",
                  "learning_rate": 0.001, "activation": "relu", "dropout": 0.1,
                  "units": 20},
    ("lstm", 2): {"batch_size": 10, "epochs": 100, "optimizer": "adam",
                  "learning_rate": 0.001, "activation": "softsign", "dropout": 0.9,
                  "units": 30},
    ("bilstm", 1): {"batch_size": 80, "epochs": 100, "optimizer": "nadam",
                    "learning_rate": 0.001, "activation": "tanh", "dropout": 0.2,
                    "units": 30},
    ("bilstm", 2): {"batch_size": 80, "epochs": 100, "optimizer": "adam",
                    "learning_rate": 0.01, "activation": "tanh", "dropout": 0.0,
                    "units": 30},
}

# Cell order: actual class 0/1 by predicted class 0/1. Values were transcribed
# from the four original confusion-matrix figures, not calculated from runs.
PUBLISHED_2021_CONFUSIONS = {
    ("lstm", 1): [[24623, 2410], [3077, 86603]],
    ("lstm", 2): [[378, 104], [15, 2273]],
    ("bilstm", 1): [[26814, 543], [152, 89204]],
    ("bilstm", 2): [[452, 9], [2, 2233]],
}

PUBLISHED_2021_ACCURACY_TIME = {
    ("lstm", 1): {"train_mean_accuracy": .944, "train_std_accuracy": .011,
                  "train_time": "45:22", "test_mean_accuracy": .944,
                  "test_std_accuracy": .011, "test_time": "00:03"},
    ("bilstm", 1): {"train_mean_accuracy": .990, "train_std_accuracy": .000,
                    "train_time": "31:42", "test_mean_accuracy": .990,
                    "test_std_accuracy": .000, "test_time": "00:14"},
    ("lstm", 2): {"train_mean_accuracy": .950, "train_std_accuracy": .007,
                  "train_time": "01:52", "test_mean_accuracy": .952,
                  "test_std_accuracy": .004, "test_time": "00:02"},
    ("bilstm", 2): {"train_mean_accuracy": .998, "train_std_accuracy": .004,
                    "train_time": "00:51", "test_mean_accuracy": .994,
                    "test_std_accuracy": .005, "test_time": "00:01"},
}
