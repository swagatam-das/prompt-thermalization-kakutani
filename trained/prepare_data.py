"""Builds the training corpus used in the paper from NLTK data archives
(https://github.com/nltk/nltk_data, gh-pages/packages/corpora/{gutenberg,brown,reuters,webtext}.zip,
unzipped into data/raw) and trains a 4096-token byte-level BPE tokenizer."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import DATA, CKPT, HF_CACHE, RES_THEORY, RES_TRAINED, RES_PRE, FIG, THEORY_SRC  # noqa: E402
import glob, re, random, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

R = DATA + "raw/"
docs = []
for f in sorted(glob.glob(R + "gutenberg/*.txt")) + sorted(glob.glob(R + "webtext/*.txt")):
    docs.append(open(f, encoding="latin-1").read())
for f in sorted(glob.glob(R + "reuters/training/*")) + sorted(glob.glob(R + "reuters/test/*")):
    docs.append(open(f, encoding="latin-1").read())
for f in sorted(glob.glob(R + "brown/c[a-r][0-9][0-9]")):
    t = open(f, encoding="latin-1").read()
    t = re.sub(r"(\S+)/\S+", r"\1", t); t = re.sub(r"[ \t]+", " ", t); t = re.sub(r"\n\s*\n+", "\n\n", t)
    t = t.replace(" ,", ",").replace(" .", ".").replace("`` ", '"').replace(" ''", '"')
    docs.append(t.strip())
random.seed(0); random.shuffle(docs)
txt = "\n<|endoftext|>\n".join(d.strip() for d in docs)
txt = re.sub(r"\n[ \t]+", "\n", txt).replace("&lt;", "<"); txt = re.sub(r"[ \t]{2,}", " ", txt)
open(DATA + "corpus.txt", "w").write(txt)

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train([DATA + "corpus.txt"],
          trainers.BpeTrainer(vocab_size=4096, special_tokens=["<|endoftext|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(DATA + "bpe4096.json")
ids = np.array(tok.encode(txt).ids, dtype=np.uint16)
split = int(len(ids) * 0.98)
ids[:split].tofile(DATA + "train.bin"); ids[split:].tofile(DATA + "val.bin")
