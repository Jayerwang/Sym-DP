#!/usr/bin/env bash
set -euo pipefail

# Run this script on AutoDL AFTER uploading the clean `Sym-DP/` skeleton to:
#   /root/autodl-tmp/Sym-DP
#
# What it does automatically (100% safe, read-only on old repo):
#   1. Copies official `original_dp_checkpoint0004.pth`
#   2. Exports the 3 verified `e3b_sym_antistall` seed weights (20261028/29/30)
#      as PURE 514,496-param weights (stripping dead recon_decoder keys) and
#      verifies `strict=True` loading into unmodified `model.py`!
#   3. Copies verified Table 1–4 `.md` & `.csv` results + `figure_trajs/*.npz`
#   4. Generates Fig 7 (Real Trajectories) & Fig 8 (TCMC Time-Series) in `paper_figures/`
#   5. Initializes Git repo pointing to https://github.com/Jayerwang/Sym-DP.git
#
# Usage on AutoDL:
#   conda activate memdp
#   bash /root/autodl-tmp/Sym-DP/scripts/sync_from_autodl_and_push.sh

OLD_REPO="${1:-/root/autodl-tmp/mem-dp-agile-flight}"
NEW_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/5] Verifying source AutoDL repo: $OLD_REPO"
test -d "$OLD_REPO/runs/e3_v1"
test -d "$OLD_REPO/results/sci_formal_3seeds"
mkdir -p "$NEW_REPO/weights" "$NEW_REPO/results/sci_formal_3seeds" "$NEW_REPO/paper_figures"

echo "[2/5] Exporting pure 514,496-parameter weights & verifying strict=True..."
cp "$OLD_REPO/weights/original_dp_checkpoint0004.pth" "$NEW_REPO/weights/original_dp_checkpoint0004.pth"

python - "$OLD_REPO" "$NEW_REPO" <<'PY'
import sys
from pathlib import Path
import torch

old_root = Path(sys.argv[1])
new_root = Path(sys.argv[2])
sys.path.insert(0, str(new_root))
from model import Model

for seed in (20261028, 20261029, 20261030):
    src = old_root / f"runs/e3_v1/quick_e3b_sym_antistall_phase2_seed{seed}/checkpoint_iter001000.pth"
    dst = new_root / f"weights/symdp_seed{seed}.pth"
    assert src.is_file(), f"Missing trained weight: {src}"
    sd = torch.load(src, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    clean = {k: v for k, v in sd.items() if not k.startswith(("recon_decoder.", "sector_head.", "v_scale_head."))}
    m = Model(10, 6)
    m.load_state_dict(clean, strict=True)
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 514496, f"Unexpected param count: {n_params}"
    torch.save(clean, dst)
    print(f"  [VERIFIED] {dst.name} -> {n_params:,} params, strict=True OK ({dst.stat().st_size/1e6:.2f} MB)")
PY

echo "[3/5] Copying verified Table 1–4 CSV & Markdown results..."
cp "$OLD_REPO"/results/sci_formal_3seeds/*.md "$NEW_REPO/results/sci_formal_3seeds/"
cp "$OLD_REPO"/results/sci_formal_3seeds/*.csv "$NEW_REPO/results/sci_formal_3seeds/"
mkdir -p "$NEW_REPO/results/sci_formal_3seeds/figure_trajs"
cp "$OLD_REPO"/results/sci_formal_3seeds/figure_trajs/*.npz "$NEW_REPO/results/sci_formal_3seeds/figure_trajs/"

echo "[4/5] Generating Fig 7 (Real Trajectories) & Fig 8 (TCMC Time-Series)..."
cd "$NEW_REPO"
python scripts/plot_real_trajs_from_npz.py
cp results/sci_formal_3seeds/paper_figures/Fig7_* "$NEW_REPO/paper_figures/"
cp results/sci_formal_3seeds/paper_figures/Fig8_* "$NEW_REPO/paper_figures/"

echo "[5/5] Checking repository size and preparing Git commit..."
du -sh "$NEW_REPO/weights" "$NEW_REPO/results" "$NEW_REPO/paper_figures" "$NEW_REPO"

if [[ ! -d "$NEW_REPO/.git" ]]; then
  git init -b main
  git remote add origin https://github.com/Jayerwang/Sym-DP.git
fi
git add .
git status -s

echo ""
echo "================================================================"
echo "[READY TO PUSH] Review git status above, then run:"
echo "  cd $NEW_REPO"
echo "  git commit -m 'Release Sym-DP + TCMC: clean 3-seed code, weights, SCI tables & vector figures'"
echo "  git push -u origin main"
echo "================================================================"
