"""Downloads the four pretrained checkpoints used in the paper from the Hugging Face Hub into
hf_models/ (override with SLG_HF). Only config.json, model.safetensors and tokenizer.json are
fetched; the models are re-implemented in JAX in hfmodels.py.

    python pretrained/download_models.py            # all four models
    python pretrained/download_models.py gpt2       # one model"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import HF_CACHE  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

MODELS = {
    "gpt2": "openai-community/gpt2",
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-160m": "EleutherAI/pythia-160m",
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B",
}
for name in (sys.argv[1:] or MODELS):
    snapshot_download(MODELS[name], local_dir=str(Path(HF_CACHE) / name),
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json"])
    print(name, "->", Path(HF_CACHE) / name)
