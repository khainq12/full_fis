#!/bin/bash
# Clean Rician K-aware experiment pipeline.
# This script creates one canonical result source for the manuscript.

set -euo pipefail

DATASET=${DATASET:-cifar10}
IMAGE_SIZE=${IMAGE_SIZE:-32}
RATIO=${RATIO:-0.1667}
BUDGET=${BUDGET:-1.0}
CHANNEL=${CHANNEL:-Rician}
DEFAULT_SNR_LIST="-10 -7 -4 -1 1 4 7 10 13"
DEFAULT_TRAIN_K_LIST="0 1 4 10"
DEFAULT_EVAL_K_LIST="0 0.25 0.5 1 2 4 10"

if [ -z "${SNR_LIST:-}" ]; then
    read -r -a SNR_LIST <<< "$DEFAULT_SNR_LIST"
else
    read -r -a SNR_LIST <<< "$SNR_LIST"
fi

if [ -z "${TRAIN_K_LIST:-}" ]; then
    read -r -a TRAIN_K_LIST <<< "$DEFAULT_TRAIN_K_LIST"
else
    read -r -a TRAIN_K_LIST <<< "$TRAIN_K_LIST"
fi

if [ -z "${EVAL_K_LIST:-}" ]; then
    read -r -a EVAL_K_LIST <<< "$DEFAULT_EVAL_K_LIST"
else
    read -r -a EVAL_K_LIST <<< "$EVAL_K_LIST"
fi
echo "SNR_LIST count = ${#SNR_LIST[@]}"
printf 'SNR_LIST[0]=[%s]\n' "${SNR_LIST[0]}"
printf 'SNR_LIST all=[%s]\n' "${SNR_LIST[*]}"
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-2}
SEED=${SEED:-1234}
OUT_ROOT=${OUT_ROOT:-exp_clean_rician_k}
SIM_ROOT=${SIM_ROOT:-paper_sims_clean_rician_k}
CANONICAL_DIR=${CANONICAL_DIR:-canonical_rician_k}
DEFAULT_FIS_MODES="linear importance_only channel_only snr_only full"
echo "SNR_LIST count = ${#SNR_LIST[@]}"
printf 'SNR_LIST[0]=[%s]\n' "${SNR_LIST[0]}"
printf 'SNR_LIST all=[%s]\n' "${SNR_LIST[*]}"
if [ -z "${FIS_MODES:-}" ]; then
    read -r -a FIS_MODES <<< "$DEFAULT_FIS_MODES"
else
    read -r -a FIS_MODES <<< "$FIS_MODES"
fi
EVAL_MODES=${EVAL_MODES:-baseline,linear,importance_only,channel_only,snr_only,full}
MODES=("${FIS_MODES[@]}")

mkdir -p "$OUT_ROOT"
rm -rf "$SIM_ROOT" "$CANONICAL_DIR"
mkdir -p "$SIM_ROOT"

BASE_DIR="$OUT_ROOT/ckpts_baseline_${CHANNEL}"
BASE_CKPT="$BASE_DIR/baseline_best.pth"

printf '\n[1/4] Train baseline across Rician K values: %s\n' "${TRAIN_K_LIST[*]}"
python train_baseline.py \
  --dataset "$DATASET" --image_size "$IMAGE_SIZE" --ratio "$RATIO" \
  --channel "$CHANNEL" --rician_k "${TRAIN_K_LIST[0]}" \
  --snr_min "${SNR_LIST[0]}" --snr_max "${SNR_LIST[$((${#SNR_LIST[@]}-1))]}" \
  --eval_snr_list "${SNR_LIST[@]}" \
  --train_rician_k_list "${TRAIN_K_LIST[@]}" \
  --eval_rician_k_list "${EVAL_K_LIST[@]}" \
  --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
  --seed "$SEED" --save_dir "$BASE_DIR"

printf '\n[2/4] Train FIS/controller variants.\n'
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
  printf '\n  Training mode=%s -> %s\n' "$mode" "$SAVE_DIR"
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

printf '\n[3/4] Evaluate each Rician K value with the same method list.\n'
JSON_LIST=()
for K in "${EVAL_K_LIST[@]}"; do
  SAVE_DIR="$SIM_ROOT/K_${K}"
  python run_paper_sims.py \
    --baseline_ckpt "$BASE_CKPT" \
    --fis_ckpt_map_json "$MAP_JSON" \
    --channel "$CHANNEL" --rician_k "$K" \
    --ratio "$RATIO" --budget "$BUDGET" \
    --snrs "${SNR_LIST[@]}" \
    --modes "$EVAL_MODES" \
    --dataset "$DATASET" --image_size "$IMAGE_SIZE" \
    --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" \
    --save_dir "$SAVE_DIR"
  JSON_LIST+=("$SAVE_DIR/paper_sims_results.json")
done

printf '\n[4/4] Generate canonical tables.\n'
python make_canonical_tables.py --json "${JSON_LIST[@]}" --output_dir "$CANONICAL_DIR"
printf '\nDone. Use %s/canonical_results.csv and %s/canonical_tables.tex as the only manuscript source.\n' "$CANONICAL_DIR" "$CANONICAL_DIR"
