# Prompt thermalization and a Kakutani transition in autoregressive language generation

Code and numerical results for

> S. Das, *Prompt thermalization and a Kakutani transition in autoregressive language generation* (2026), submitted to Physical Review E.
> arXiv: `ARXIV-ID` (to be added).

The paper treats autoregressive generation as a growth process whose prompt is a boundary
condition. It proves three results for a class of Transformer decoders that contains every
pre-normalization Transformer:

1. **Finite memory gives equilibrium without criticality.** A window decoder is a primitive
   transfer-matrix process; it obeys an H theorem and has no phase transition at temperature T > 0.
2. **Bounded attention thermalizes the prompt.** The relative entropy between the path measures
   induced by two prompts is bounded uniformly in length and scales as T⁻², while their
   total-variation distance can grow without bound.
3. **A Kakutani transition.** An attention bias toward the prompt that grows as λ ln t makes the
   infinite-length measures mutually singular above a threshold (exactly λ_c = 1/4 for one layer).

This repository contains the exact computations, the random-Transformer experiments, two small
decoders trained from scratch, the evaluations of GPT-2, Pythia-70M/160M and Qwen2.5-0.5B, and the
scripts that turn the saved results into every figure of the paper. Everything runs on a CPU.

## Repository layout

```
paths.py                 central paths (override with environment variables, see below)
theory/                  exact chains, Kakutani construction, random Transformers, analysis scripts
  tfm.py                 minimal numpy Transformer used by the random-Transformer experiments
  exp1_dilution.py       prompt dilution in random Transformers           -> results/theory/exp1.json
  exp2_kakutani.py       exact Kakutani construction                      -> results/theory/exp2.json
  exp3_window.py         exact window decoders and Kac-type chain         -> results/theory/exp3.json
  exp4_identities.py     Gibbs identities and typicality checks           -> results/theory/exp4.json
  exp5_temp.py           T^2 law in random Transformers                   -> results/theory/exp5.json
  exp6_depth_bias.py     depth scaling and additive bias, L = 1-8         -> results/theory/exp6.json
  figures.py             Figs. 1 and 3
  analyze_rev.py         Figs. 2 and 4, results/theory/rev_summary.json
  field_fig.py           Fig. 7, results/theory/field_summary.json
  analyze_fss.py         Fig. 6 (finite-size scaling), results/theory/fss_summary.json
trained/                 the two 4-layer decoders trained from scratch (JAX)
  model.py               decoder with standard or learned length-scaled attention
  prepare_data.py        builds the corpus, BPE tokenizer and token files
  train.py               training
  evaluate.py            thermalization (e1), temperature law (e2), sliding windows (e3)
  bias_sweep.py          additive prompt bias, 22 prompt pairs
  attn_prompt.py         effective prompt field (attention mass on the prompt)
  intervention.py        multiplicative scaling at inference, Fig. 8
  analyze.py             Figs. 9 and 10, results/trained/summary.json
pretrained/              GPT-2, Pythia and Qwen2.5 re-implemented in JAX
  download_models.py     fetches the checkpoints from the Hugging Face Hub
  hfmodels.py            model definitions and weight loading
  hf_eval.py             thermalization, temperature law, window scans, score diagnostics
  hf_rev.py              Gutenberg prompts, extra Qwen2.5 pairs, finite-size scan
  attn_mass.py           attention mass on prompt tokens
  analyze_hf.py          Fig. 5, results/pretrained/summary_pretrained.json
data/                    tokenizer and held-out tokens used in the paper; download_data.py
results/                 all raw and summarized numerical results (JSON and NumPy)
figures/                 the figures of the paper as produced by the scripts
scripts/                 reproduce_figures.sh and run_all.sh
```

## Installation

Tested with Python 3.13 on Linux, CPU only (2 cores, 8 GB RAM).

```bash
git clone https://github.com/swagatam-das/prompt-thermalization-kakutani.git
cd prompt-thermalization-kakutani
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the figures from the saved results

All numerical results are in `results/`, so the figures can be rebuilt without rerunning any
experiment (about 15 minutes on two cores, most of it bootstrap resampling):

```bash
bash scripts/reproduce_figures.sh
```

| Figure in the paper | File | Script | Input data |
|---|---|---|---|
| Fig. 1, finite-memory decoders | `fig_window.pdf` | `theory/figures.py` | `results/theory/exp3.json` |
| Fig. 2, Kakutani construction | `fig_kakutani.pdf` | `theory/analyze_rev.py` | `results/theory/exp2.json` |
| Fig. 3, dilution in random Transformers | `fig_dilution.pdf` | `theory/figures.py` | `results/theory/exp1.json` |
| Fig. 4, additive prompt bias | `fig_bias.pdf` | `theory/analyze_rev.py` | `exp6.json`, `results/trained/bias*_std_KL.npy`, `results/pretrained/e1_bias*_gpt2_*.npy` |
| Fig. 5, pretrained thermalization | `fig_pretrained.pdf` | `pretrained/analyze_hf.py` | `results/pretrained/e1_*`, `e2_pythia-160m.json` |
| Fig. 6, finite-size scaling | `fig_pretrained_window.pdf` | `theory/analyze_fss.py` | `results/pretrained/e3x_*`, `exp3.json` |
| Fig. 7, effective prompt field | `fig_field.pdf` | `theory/field_fig.py` | `results/trained/big_*_KL.npy`, `attn_prompt_curves.npz` |
| Fig. 8, multiplicative scaling | `fig_intervention.pdf` | `trained/intervention.py plot` | `results/trained/interv*` |
| Fig. 9, trained decoders | `fig_trained_prompt.pdf` | `trained/analyze.py` | `results/trained/e1.json`, `e2_*.json` |
| Fig. 10, trained decoders, sliding windows | `fig_trained_window.pdf` | `trained/analyze.py` | `results/trained/e3*` |

`pretrained/analyze_hf.py` also writes an older eight-chain version of `fig_pretrained_window.pdf`;
`theory/analyze_fss.py` runs after it in `reproduce_figures.sh` and replaces it with the
finite-size-scaling figure used in the paper.

Numbers quoted in the text can be found in `results/theory/rev_summary.json` (bootstrap intervals,
additive-bias sweeps, essential singularity), `field_summary.json` (paired comparison of the two
trained decoders), `fss_summary.json` (finite-size scaling and prompt-source robustness),
`results/trained/summary.json` and `results/pretrained/summary_pretrained.json`.

## Rerunning the experiments

`scripts/run_all.sh` lists every experiment in the order used for the paper, with the exact
arguments. Each step skips itself if its output exists, so delete a result file to recompute it.
Some measured run times on two CPU cores, as a guide:

| Step | Time |
|---|---|
| Training the standard / length-scaled decoder (700 steps) | 45 / 65 min |
| Multiplicative-scaling intervention, 5 values of c (`trained/intervention.py`) | about 10 min |
| GPT-2 thermalization, 16 sequences of 1024 tokens | about 6 min |
| Qwen2.5-0.5B thermalization, 4 sequences of 4096 tokens | about 1 h |
| Pythia-70M finite-size scan, 7 windows x 11 temperatures x 16 chains | about 75 min |

Downloading the four pretrained checkpoints takes about 2 GB of disk space; Qwen2.5-0.5B needs
about 4 GB of RAM in float32.

The trained checkpoints (`std.pkl`, `ssmax.pkl`, 17 MB each) are attached to the GitHub release
and archived on Zenodo. Place them in `checkpoints/` to rerun the trained-decoder evaluations
without retraining. Retraining reproduces the decoders up to floating-point nondeterminism.

### Paths

All paths are defined in `paths.py` relative to the repository root. They can be redirected with
environment variables: `SLG_DATA`, `SLG_CKPT`, `SLG_HF` (pretrained weights, default `hf_models/`),
`SLG_RES_THEORY`, `SLG_RES_TRAINED`, `SLG_RES_PRE` and `SLG_FIG`.

## Data and models

- **Corpora.** Gutenberg, Brown, Reuters and Webtext from the NLTK data collection, downloaded by
  `data/download_data.py` and not redistributed here. `data/bpe4096.json` (the tokenizer) and
  `data/val.bin` (the held-out split used in all evaluations) are included so that results can
  be reproduced exactly; each corpus remains under its own terms of use.
- **Pretrained models.** `openai-community/gpt2`, `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`
  and `Qwen/Qwen2.5-0.5B` from the Hugging Face Hub, used under their respective licenses and not
  redistributed. They are re-implemented in JAX in `pretrained/hfmodels.py`; the implementations
  are checked by their held-out losses and greedy continuations.

## Citation

If you use this code or these results, please cite the paper (see `CITATION.cff`). A BibTeX entry
will be added when the arXiv identifier is available.

## License

Code: MIT License (see `LICENSE`). Numerical results and figures: CC BY 4.0.
