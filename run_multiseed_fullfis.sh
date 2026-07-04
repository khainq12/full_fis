#!/usr/bin/env bash
# Multi-seed clean run for the Full-FIS manuscript.
# Place this file inside the extracted fullfis_v4_kmix_clean/fullfis_v2 directory,
# then run: bash run_multiseed_fullfis.sh
# This script excludes full_k from the main experiment because the current manuscript
# uses Full-FIS as the proposed method.

set -euo pipefail

DATASET=${DATASET:-cifar10}
IMAGE_SIZE=${IMAGE_SIZE:-32}
RATIO=${RATIO:-0.1667}
BUDGET=${BUDGET:-1.0}
CHANNEL=${CHANNEL:-Rician}
SNR_LIST=(${SNR_LIST:-'-10 -7 -4 -1 1 4 7 10 13'})
TRAIN_K_LIST=(${TRAIN_K_LIST:-'0 1 4 10'})
EVAL_K_LIST=(${EVAL_K_LIST:-'0 1 4 10'})
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-2}
SEEDS=(${SEEDS:-'1234 2026 3407'})
MULTI_ROOT=${MULTI_ROOT:-multiseed_fullfis}
MODES=(linear importance_only channel_only snr_only full)

mkdir -p "$MULTI_ROOT"

for SEED in "${SEEDS[@]}"; do
  echo "============================================================"
  echo "Running seed=${SEED}"
  echo "============================================================"

  OUT_ROOT="$MULTI_ROOT/seed_${SEED}/exp_clean_rician_k"
  SIM_ROOT="$MULTI_ROOT/seed_${SEED}/paper_sims_clean_rician_k"
  CANONICAL_DIR="$MULTI_ROOT/seed_${SEED}/canonical_rician_k"

  mkdir -p "$OUT_ROOT"
  rm -rf "$SIM_ROOT" "$CANONICAL_DIR"
  mkdir -p "$SIM_ROOT"

  BASE_DIR="$OUT_ROOT/ckpts_baseline_${CHANNEL}"
  BASE_CKPT="$BASE_DIR/baseline_best.pth"

  echo "[1/4] Train baseline: seed=${SEED}"
  python train_baseline.py \
    --dataset "$DATASET" --image_size "$IMAGE_SIZE" --ratio "$RATIO" \
    --channel "$CHANNEL" --rician_k "${TRAIN_K_LIST[0]}" \
    --snr_min "${SNR_LIST[0]}" --snr_max "${SNR_LIST[$((${#SNR_LIST[@]}-1))]}" \
    --eval_snr_list "${SNR_LIST[@]}" \
    --train_rician_k_list "${TRAIN_K_LIST[@]}" \
    --eval_rician_k_list "${EVAL_K_LIST[@]}" \
    --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
    --seed "$SEED" --save_dir "$BASE_DIR"

  echo "[2/4] Train Full-FIS and ablation controllers: seed=${SEED}"
  MAP_JSON="$OUT_ROOT/fis_ckpt_map.json"
  rm -f "$MAP_JSON"
  printf '{\n' > "$MAP_JSON"
  first=true
  for mode in "${MODES[@]}"; do
    SAVE_DIR="$OUT_ROOT/ckpts_${mode}_${CHANNEL}"
    if [ "$mode" = "snr_only" ]; then
      EXTRA="--snr_only_use_baseline_backbone"
    else
      EXTRA=""
    fi
    echo "  Training mode=${mode}"
    python train_fis_power.py \
      --dataset "$DATASET" --image_size "$IMAGE_SIZE" --ratio "$RATIO" \
      --channel "$CHANNEL" --rician_k "${TRAIN_K_LIST[0]}" \
      --mode "$mode" --budget "$BUDGET" \
      --snr_min "${SNR_LIST[0]}" --snr_max "${SNR_LIST[$((${#SNR_LIST[@]}-1))]}" \
      --train_snr_list "${SNR_LIST[@]}" --eval_snr_list "${SNR_LIST[@]}" \
      --train_rician_k_list "${TRAIN_K_LIST[@]}" \
      --eval_rician_k_list "${EVAL_K_LIST[@]}" \
      --baseline_ckpt "$BASE_CKPT" \
      --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
      --seed "$SEED" --save_dir "$SAVE_DIR" $EXTRA
    if [ "$first" = true ]; then first=false; else printf ',\n' >> "$MAP_JSON"; fi
    printf '  "%s": "%s/fis_power_best.pth"' "$mode" "$SAVE_DIR" >> "$MAP_JSON"
  done
  printf '\n}\n' >> "$MAP_JSON"

  echo "[3/4] Evaluate all K values: seed=${SEED}"
  JSON_LIST=()
  for K in "${EVAL_K_LIST[@]}"; do
    SAVE_DIR="$SIM_ROOT/K_${K}"
    python run_paper_sims.py \
      --baseline_ckpt "$BASE_CKPT" \
      --fis_ckpt_map_json "$MAP_JSON" \
      --channel "$CHANNEL" --rician_k "$K" \
      --ratio "$RATIO" --budget "$BUDGET" \
      --snrs "${SNR_LIST[@]}" \
      --modes baseline,linear,importance_only,channel_only,snr_only,full \
      --dataset "$DATASET" --image_size "$IMAGE_SIZE" \
      --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
      --save_dir "$SAVE_DIR"
    JSON_LIST+=("$SAVE_DIR/paper_sims_results.json")
  done

  echo "[4/4] Generate per-seed canonical tables: seed=${SEED}"
  python make_canonical_tables.py --json "${JSON_LIST[@]}" --output_dir "$CANONICAL_DIR"
done

echo "Aggregating seeds into mean±std tables."
python aggregate_multiseed_results.py \
  --input_glob "$MULTI_ROOT/seed_*/canonical_rician_k/canonical_results.csv" \
  --output_dir "$MULTI_ROOT/canonical_multiseed"

echo "Done. Use $MULTI_ROOT/canonical_multiseed/multiseed_summary.csv and LaTeX tables as manuscript sources."
