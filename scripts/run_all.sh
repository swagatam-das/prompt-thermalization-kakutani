#!/usr/bin/env bash
# Every experiment of the paper, with the arguments used. Each step is skipped if its output
# already exists; delete an output file to recompute it. Run from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
R=results
run() { local out=$1; shift; if [ -e "$out" ]; then echo "skip: $out"; else echo "run:  $*"; "$@"; fi; }

# --- Exact computations and random Transformers (Secs. VI A-B) ---
run $R/theory/exp1.json python theory/exp1_dilution.py
run $R/theory/exp2.json python theory/exp2_kakutani.py
run $R/theory/exp3.json python theory/exp3_window.py
run $R/theory/exp4.json python theory/exp4_identities.py
run $R/theory/exp5.json python theory/exp5_temp.py
run $R/theory/exp6.json python theory/exp6_depth_bias.py

# --- Trained decoders (Sec. VI C) ---
run data/raw/brown python data/download_data.py
run data/train.bin python trained/prepare_data.py      # note: rebuilds data/bpe4096.json and val.bin
run checkpoints/std.pkl   python trained/train.py std   700 8 1024
run checkpoints/ssmax.pkl python trained/train.py ssmax 700 8 1024
run $R/trained/e1.json python trained/evaluate.py e1 std ssmax
run $R/trained/e2_std.json   python trained/evaluate.py e2 std
run $R/trained/e2_ssmax.json python trained/evaluate.py e2 ssmax
run $R/trained/e3.json python trained/evaluate.py e3
run $R/trained/bias1.0_std_KL.npy python trained/bias_sweep.py
run $R/trained/attn_prompt.json  python trained/attn_prompt.py
run $R/trained/interv_c0.4_KL.npy python trained/intervention.py

# --- Pretrained models (Sec. VI D) ---
run hf_models/Qwen2.5-0.5B/model.safetensors python pretrained/download_models.py
run $R/pretrained/e1_gpt2.json         python pretrained/hf_eval.py e1 gpt2 1024 8 2
run $R/pretrained/e1_pythia-70m.json   python pretrained/hf_eval.py e1 pythia-70m 2048 8 2
run $R/pretrained/e1_pythia-160m.json  python pretrained/hf_eval.py e1 pythia-160m 2048 8 2
run $R/pretrained/e1_Qwen2.5-0.5B.json python pretrained/hf_eval.py e1 Qwen2.5-0.5B 4096 4 1 2
run $R/pretrained/e2_pythia-160m.json  python pretrained/hf_eval.py e2 pythia-160m 1024 4 2
for m in gpt2 pythia-70m pythia-160m Qwen2.5-0.5B; do
  run $R/pretrained/diag_$m.json python pretrained/hf_eval.py diag $m 1024
done
run $R/pretrained/mass_gpt2.json       python pretrained/attn_mass.py gpt2 1024
run $R/pretrained/mass_pythia-70m.json python pretrained/attn_mass.py pythia-70m 2048
for pb in 0.0 0.25 0.5 0.75 1.0; do      # additive prompt bias in GPT-2
  run $R/pretrained/e1_bias${pb}_gpt2.json env PBIAS=$pb TAG=_bias$pb python pretrained/hf_eval.py e1 gpt2 1024 24 1
done
run $R/pretrained/gut_gpt2_KL.npy        python pretrained/hf_rev.py gut gpt2 1024 32
run $R/pretrained/gut_pythia-160m_KL.npy python pretrained/hf_rev.py gut pythia-160m 2048 16
run $R/pretrained/e3x_pythia-70m.json    python pretrained/hf_rev.py e3x pythia-70m
run $R/pretrained/more2_Qwen2.5-0.5B_KL.npy env BS=2 python pretrained/hf_rev.py more Qwen2.5-0.5B 2048 8 2

# --- Figures ---
bash scripts/reproduce_figures.sh
