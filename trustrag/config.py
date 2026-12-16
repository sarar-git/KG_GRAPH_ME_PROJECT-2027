import copy
import os
import random

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None, overrides=None):
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    cfg["data_dir"] = os.path.join(ROOT, cfg["data_dir"]) if not os.path.isabs(cfg["data_dir"]) else cfg["data_dir"]
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    return cfg


def data_path(cfg, *parts):
    p = os.path.join(cfg["data_dir"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def clone(cfg):
    return copy.deepcopy(cfg)
