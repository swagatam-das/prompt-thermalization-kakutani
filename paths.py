"""Central paths for the repository. Every script imports this module, so the code runs from any
checkout location. Each directory can be overridden with an environment variable."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _dir(env, default):
    p = Path(os.environ.get(env, default)).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return str(p) + os.sep


DATA = _dir("SLG_DATA", ROOT / "data")                    # corpora, tokenizer, token files
CKPT = _dir("SLG_CKPT", ROOT / "checkpoints")             # trained 4-layer decoders (*.pkl)
HF_CACHE = _dir("SLG_HF", ROOT / "hf_models")             # pretrained weights (download_models.py)
RES_THEORY = _dir("SLG_RES_THEORY", ROOT / "results" / "theory")
RES_TRAINED = _dir("SLG_RES_TRAINED", ROOT / "results" / "trained")
RES_PRE = _dir("SLG_RES_PRE", ROOT / "results" / "pretrained")
FIG = _dir("SLG_FIG", ROOT / "figures")
THEORY_SRC = str(ROOT / "theory") + os.sep

for sub in ("theory", "trained", "pretrained"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))
