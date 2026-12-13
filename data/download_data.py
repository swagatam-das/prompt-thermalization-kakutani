"""Downloads the four public-domain NLTK corpora used in the paper (Gutenberg, Brown, Reuters,
Webtext) from the nltk_data repository and unpacks them into data/raw/.

    python data/download_data.py

The tokenizer (data/bpe4096.json) and the held-out token file (data/val.bin) used in the paper
are already in the repository; trained/prepare_data.py rebuilds them together with train.bin."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA  # noqa: E402

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{}.zip"
raw = Path(DATA) / "raw"
raw.mkdir(parents=True, exist_ok=True)
for name in ["gutenberg", "brown", "reuters", "webtext"]:
    if (raw / name).exists():
        print(f"{name}: already present")
        continue
    print(f"{name}: downloading")
    with urllib.request.urlopen(URL.format(name)) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(raw)
print("corpora in", raw)
