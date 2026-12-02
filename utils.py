
import logging
import os
import random
import sys

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve


def get_last_k_checkpoints(path, config, run_id, last_epoch, k):
    step = config["training"]["save_interval"]
    ckpts = []
    for e in range(last_epoch, last_epoch - k * step, -step):
        _path = path
        _path = os.path.join(_path, run_id, f"model_epoch_{e}.pth")
        print(_path)
        if os.path.exists(_path):
            ckpts.append(_path)
    return ckpts


def get_logger(name: str | None = None) -> logging.Logger:
    logger_name = name or __name__
    logger = logging.getLogger(logger_name)

    # Only configure if not already configured
    if not logger.hasHandlers():
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger


class suppress_output:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr

        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr


def compute_eer(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    print("Unique labels:", np.unique(labels))
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan
    print("Labels shape:", labels.shape)
    print("Scores shape:", scores.shape)
    print("Any NaN scores:", np.isnan(scores).any())
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    eer_threshold = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    return eer, eer_threshold


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
