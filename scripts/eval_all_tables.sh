#!/usr/bin/env bash
set -euo pipefail

# Reproduce all 4 SCI paper tables + paired trajectories + vector figures
# directly from the pretrained 3-seed weights in weights/symdp_seed*.pth.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=1

python -u evaluation/eval_sci_formal_suite.py \
  --suite all \
  --seeds 20261028,20261029,20261030 \
  --speeds 4,6,8 \
  --num-episodes 15 \
  --out-dir results/sci_formal_3seeds

python -u scripts/plot_real_trajs_from_npz.py
python -u scripts/generate_paper_figures.py
echo "[ALL DONE] Tables in results/sci_formal_3seeds/ and figures in paper_figures/"
