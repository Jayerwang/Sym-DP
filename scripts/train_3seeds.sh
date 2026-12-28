#!/usr/bin/env bash
set -euo pipefail

# Reproduce all 3 Sym-DP seeds from official Original DP (0004) initialization.
# ~22 min per seed on RTX 4090 (~66 min total for all 3 seeds).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=1

INIT="$ROOT/weights/original_dp_checkpoint0004.pth"
test -s "$INIT"

for SEED in 20261028 20261029 20261030; do
  OUT="$ROOT/runs/symdp_seed${SEED}"
  DEST="$ROOT/weights/symdp_seed${SEED}.pth"
  if [[ -s "$DEST" ]]; then
    echo "[SKIP] Existing weight: $DEST"
    continue
  fi
  echo "=================================================="
  echo "[TRAIN] Sym-DP seed=${SEED} (Phase 1: 1000 + Phase 2: 1000)"
  echo "=================================================="
  python -u -m symdp.train \
    --resume "$INIT" \
    --out-dir "$OUT" \
    --seed "$SEED" \
    --batch-size 64 \
    --timesteps 150 \
    --phase1-iters 1000 \
    --phase2-iters 1000 \
    --coef-v 0.6 \
    --coef-collide 13.5 \
    --coef-obj-avoidance 3.0 \
    --coef-v-pred 2.0 \
    --coef-sym 0.5 \
    --coef-stall 1.0 \
    --coef-goal-prog 0.5
  cp "$OUT/symdp_final.pth" "$DEST"
  echo "[DONE] Copied clean deploy weight -> $DEST"
done
