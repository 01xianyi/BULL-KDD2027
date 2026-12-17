#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python train.py --task A_to_C --seed 200 --device cuda \
  --epochs 220 --entropy_ramp_epochs 500 \
  --lambda1 120 --neighbor_type ppmi \
  --feat_mask_rate 0.1 --edge_drop_rate 0.1 \
  --lambda_nei 0.5 --lambda_g 0.1 --gamma 0.3 --eta 0.3 \
  --lambda_pl 0.05 --lambda_align 0.01 --pl_warmup 80 \
  --lambda_meta 0.01 --meta_lr 0.05 --meta_warmup 50 \
  --beta_s 0.1 --beta_e 0.01 --meta_temperature 1.0
