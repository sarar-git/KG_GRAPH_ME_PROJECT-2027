"""Phase 1, step 1: download one Amazon Reviews 2023 category and keep a clean sample.
Usage: python scripts/prepare_data.py
"""
import _path  # noqa
from trustrag.config import load_config
from trustrag.data import prepare

if __name__ == "__main__":
    cfg = load_config()
    n_p, n_r = prepare(cfg)
    print(f"Done: {n_p} products and {n_r} reviews in {cfg['data_dir']}")
