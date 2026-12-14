"""Shared helpers: config loading, path resolution, cached stage-0 loaders."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def load_config(paths_file=None, params_file=None):
    paths_file = paths_file or PROJECT / "config" / "paths.yaml"
    params_file = params_file or PROJECT / "config" / "params.yaml"
    with open(paths_file, encoding="utf-8") as f:
        paths = yaml.safe_load(f)
    with open(params_file, encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return paths, params


def data_path(paths, key, mkdir=False):
    """Resolve a path from paths.yaml relative to data_root (never inside the project folder)."""
    root = Path(paths["data_root"])
    rel = paths[key] if key in paths else paths["stage_dirs"][key]
    p = Path(root / rel)
    if str(p).lower().startswith(str(PROJECT).lower()):
        raise ValueError("Large data must not be written inside the project folder.")
    if mkdir:
        p.mkdir(parents=True, exist_ok=True)
    return p


def local_results(sub=""):
    p = PROJECT / "results" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_stage0(paths):
    """Return (cells DataFrame, log-normalised expression float32 [n x genes], gene list)."""
    d = data_path(paths, "stage0")
    cells = pd.read_parquet(d / "cells.parquet")
    expr = np.load(d / "lognorm.npy", mmap_mode="r")
    genes = pd.read_csv(d / "genes.csv")["gene"].tolist()
    return cells, expr, genes
