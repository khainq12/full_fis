#!/bin/bash
#=============================================================================
#  run_all.sh
#  Train + Diagnose + Paper Sims cho 3 kênh:
#    AWGN | Rayleigh No-EQ | Rayleigh EQ
#
#  Dùng: bash run_all.sh [tùy chọn]
#
#  Tùy chọn kênh (mặc định: chạy cả 3):
#    --awgn        : chỉ chạy AWGN
#    --noeq        : chỉ chạy Rayleigh no-equalize
#    --eq          : chỉ chạy Rayleigh equalize
#    --rayleigh    : chạy cả Rayleigh (no-eq + eq)
#
#  Tùy chọn phần (mặc định: chạy cả 3 phần):
#    --train-only  : chỉ train (Part 1)
#    --diag-only   : chỉ diagnose (Part 2)
#    --sims-only   : chỉ paper sims PSNR/SSIM (Part 3)
#
#  Tùy chọn khác:
#    --fast        : chế độ nhanh (chỉ 3 SNR: 1 7 13)
#    --snr N       : SNR dB cho diagnose (mặc định: 1)
#    --dry         : chỉ in lệnh, không chạy thực sự
#=============================================================================

set -uo pipefail

# --------------- CẤU HÌNH CHÍNH ---------------
DATASET="cifar10"
IMAGE_SIZE=32
BUDGET=1.0
RATIO=0.1667
BASE_DIR="exp_ctx"
SNR_DB=1
FIS_CKPT_NAME="fis_power_best.pth"
BASELINE_CKPT_NAME="baseline_best.pth"

# --------------- SNR RANGE (Round 2) ---------------
SNR_MIN=-10
SNR_MAX=13
# Extended SNR list matching fix_rayleigh_only.py
TRAIN_SNR="-10 -7 -4 -1 1 4 7 10 13"
EVAL_SNR="-10 -7 -4 -1 1 4 7 10 13"

# --------------- Warm-start (Round 2) ---------------
# Match fix_rayleigh_only.py settings
WARMSTART_CONTROLLER_EPOCHS=40
FINETUNE_LR=0.0002

# --------------- Chế độ ---------------
TRAIN_ONLY=false
DIAG_ONLY=false
SIMS_ONLY=false
DRY_RUN=false

# --------------- Chọn kênh ---------------
RUN_AWGN=true
RUN_NOEQ=true
RUN_EQ=true

# --------------- Parse args ---------------
for arg in "$@"; do
    case $arg in
        --awgn)         RUN_NOEQ=false; RUN_EQ=false ;;
        --noeq)         RUN_AWGN=false; RUN_EQ=false ;;
        --eq)           RUN_AWGN=false; RUN_NOEQ=false ;;
        --rayleigh)     RUN_AWGN=false ;;
        --snr)          shift; SNR_DB="${1:-1}" ;;
        --train-only)   DIAG_ONLY=false; SIMS_ONLY=false; TRAIN_ONLY=true ;;
        --diag-only)    TRAIN_ONLY=false; SIMS_ONLY=false; DIAG_ONLY=true ;;
        --sims-only)    TRAIN_ONLY=false; DIAG_ONLY=false; SIMS_ONLY=true ;;
        --fast)         TRAIN_SNR="1 7 13"; EVAL_SNR="1 7 13" ;;
        --dry)          DRY_RUN=true ;;
    esac
done

if [ "$DRY_RUN" = true ]; then echo "DRY RUN - only printing commands"; fi

# ================================================================
#  HÀM TRA CỨU ĐƯỜNG DẪN
# ================================================================

# Baseline checkpoint directory
# $1 = TAG (awgn | noeq | eq)
baseline_dir() {
    local tag="$1"
    case "$tag" in
        awgn) echo "${BASE_DIR}/ckpts_baseline_AWGN" ;;
        noeq) echo "${BASE_DIR}/ckpts_noeq_baseline_Rayleigh" ;;
        eq)   echo "${BASE_DIR}/ckpts_eq_baseline_Rayleigh" ;;
        *)    echo "baseline_dir: TAG khong hop le '$tag'" >&2; return 1 ;;
    esac
}

# FIS checkpoint directory
# $1 = TAG (awgn | noeq | eq)
# $2 = MODE (linear | importance_only | snr_only | full)
fis_dir() {
    local tag="$1"
    local mode="$2"
    case "$tag" in
        awgn) echo "${BASE_DIR}/ckpts_${mode}_AWGN_round2" ;;
        noeq) echo "${BASE_DIR}/ckpts_noeq_${mode}_Rayleigh_round2" ;;
        eq)   echo "${BASE_DIR}/ckpts_eq_${mode}_Rayleigh_round2" ;;
        *)    echo "fis_dir: TAG khong hop le '$tag'" >&2; return 1 ;;
    esac
}

# Channel label cho train/eval
channel_label() {
    case "$1" in
        awgn) echo "AWGN" ;;
        noeq|eq) echo "Rayleigh" ;;
        *) echo "channel_label: TAG khong hop le '$1'" >&2; return 1 ;;
    esac
}

# Cờ rayleigh_equalize
equalize_flag() {
    if [ "$1" = "eq" ]; then echo "--rayleigh_equalize"; else echo ""; fi
}

# ================================================================
#  HÀM CHẠY
# ================================================================

# --- Part 1: Train Baseline ---
run_baseline() {
    local TAG=$1
    local CHANNEL
    CHANNEL=$(channel_label "$TAG")
    local EXTRA_FLAG
    EXTRA_FLAG=$(equalize_flag "$TAG")
    local SAVE_DIR
    SAVE_DIR=$(baseline_dir "$TAG")

    local CMD="python train_baseline.py \
  --dataset ${DATASET} --image_size ${IMAGE_SIZE} \
  --channel ${CHANNEL} \
  --snr_min ${SNR_MIN} --snr_max ${SNR_MAX} \
  --eval_snr_list ${EVAL_SNR} \
  --save_dir ${SAVE_DIR} ${EXTRA_FLAG}"

    echo ""
    echo "============================================================"
    echo "  [${DONE}/${TOTAL}] BASELINE ${TAG} | Channel: ${CHANNEL}"
    echo "  ${SAVE_DIR}/"
    echo "============================================================"
    echo "$CMD"
    echo ""
    [ "$DRY_RUN" = false ] && eval "$CMD"
}

# --- Part 1: Train FIS (với warm-start từ baseline) ---
run_fis() {
    local MODE=$1
    local TAG=$2
    local CHANNEL
    CHANNEL=$(channel_label "$TAG")
    local EXTRA_FLAG
    EXTRA_FLAG=$(equalize_flag "$TAG")
    local SAVE_DIR
    SAVE_DIR=$(fis_dir "$TAG" "$MODE")

    local BASELINE_CKPT="$(baseline_dir "$TAG")/${BASELINE_CKPT_NAME}"
    local WARMSTART_FLAG=""

    if [ -f "${BASELINE_CKPT}" ]; then
        WARMSTART_FLAG="--baseline_ckpt ${BASELINE_CKPT} \
  --warmstart_controller_only_epochs ${WARMSTART_CONTROLLER_EPOCHS} \
  --finetune_lr ${FINETUNE_LR}"
        echo "  Warm-start: ${BASELINE_CKPT}"
    else
        echo "  WARNING: Baseline not found: ${BASELINE_CKPT} — training from scratch"
    fi

    local CMD="python train_fis_power.py \
  --dataset ${DATASET} --image_size ${IMAGE_SIZE} \
  --channel ${CHANNEL} --mode ${MODE} --budget ${BUDGET} \
  --snr_min ${SNR_MIN} --snr_max ${SNR_MAX} \
  --train_snr_list ${TRAIN_SNR} \
  --eval_snr_list ${EVAL_SNR} \
  --save_dir ${SAVE_DIR} ${WARMSTART_FLAG} ${EXTRA_FLAG}"

    echo ""
    echo "============================================================"
    echo "  [${DONE}/${TOTAL}] ${MODE} (${TAG}) | Channel: ${CHANNEL}"
    echo "  ${SAVE_DIR}/"
    echo "============================================================"
    echo "$CMD"
    echo ""
    [ "$DRY_RUN" = false ] && eval "$CMD"
}

# --- Part 2: Diagnose ---
run_diag() {
    local TAG=$1
    local CHANNEL
    CHANNEL=$(channel_label "$TAG")
    local EXTRA_FLAG
    EXTRA_FLAG=$(equalize_flag "$TAG")
    local SAVE_DIR="diag_${TAG}_snr${SNR_DB}"

    local CKPT_BASE="$(baseline_dir "$TAG")/${BASELINE_CKPT_NAME}"
    local CKPT_LIN="$(fis_dir "$TAG" "linear")/${FIS_CKPT_NAME}"
    local CKPT_IMP="$(fis_dir "$TAG" "importance_only")/${FIS_CKPT_NAME}"
    local CKPT_SNR="$(fis_dir "$TAG" "snr_only")/${FIS_CKPT_NAME}"
    local CKPT_FULL="$(fis_dir "$TAG" "full")/${FIS_CKPT_NAME}"

    local CMD="python diagnose_controller.py \
  --baseline_ckpt ${CKPT_BASE} \
  --linear_ckpt ${CKPT_LIN} \
  --importance_only_ckpt ${CKPT_IMP} \
  --snr_only_ckpt ${CKPT_SNR} \
  --full_ckpt ${CKPT_FULL} \
  --channel ${CHANNEL} --snr_db ${SNR_DB} --ratio ${RATIO} ${EXTRA_FLAG} \
  --save_dir ${SAVE_DIR}"

    echo ""
    echo "============================================================"
    echo "  DIAGNOSE [${TAG}] ${CHANNEL} | SNR = ${SNR_DB} dB"
    echo "  ${SAVE_DIR}/"
    echo "============================================================"
    echo "$CMD"
    echo ""
    [ "$DRY_RUN" = false ] && eval "$CMD"
}

# --- Part 3: Paper Sims (PSNR/SSIM toàn bộ test set) ---
run_paper_sims() {
    local TAG=$1
    local CHANNEL
    CHANNEL=$(channel_label "$TAG")
    local EXTRA_FLAG
    EXTRA_FLAG=$(equalize_flag "$TAG")
    local SAVE_DIR="paper_sims_${TAG}"

    # Tạo JSON map cho FIS checkpoints
    local MAP_FILE=".tmp_fis_map_${TAG}.json"
    cat > "${MAP_FILE}" << MAP_EOF
{
  "linear":            "$(fis_dir "$TAG" "linear")/${FIS_CKPT_NAME}",
  "importance_only":   "$(fis_dir "$TAG" "importance_only")/${FIS_CKPT_NAME}",
  "snr_only":          "$(fis_dir "$TAG" "snr_only")/${FIS_CKPT_NAME}",
  "full":              "$(fis_dir "$TAG" "full")/${FIS_CKPT_NAME}"
}
MAP_EOF

    local CKPT_BASE="$(baseline_dir "$TAG")/${BASELINE_CKPT_NAME}"

    local CMD="python run_paper_sims.py \
  --baseline_ckpt ${CKPT_BASE} \
  --fis_ckpt_map_json ${MAP_FILE} \
  --channel ${CHANNEL} \
  --ratio ${RATIO} \
  --budget ${BUDGET} \
  --snrs ${EVAL_SNR} \
  --modes baseline,linear,importance_only,snr_only,full \
  --dataset ${DATASET} --image_size ${IMAGE_SIZE} \
  --batch_size 128 \
  --save_dir ${SAVE_DIR} ${EXTRA_FLAG}"

    echo ""
    echo "============================================================"
    echo "  PAPER SIMS [${TAG}] ${CHANNEL}"
    echo "  ${SAVE_DIR}/"
    echo "============================================================"
    echo "$CMD"
    echo ""
    [ "$DRY_RUN" = false ] && eval "$CMD"

    rm -f "${MAP_FILE}"
}

# ================================================================
#  PART 1 — TRAIN BASELINE + FIS
# ================================================================

if [ "$DIAG_ONLY" = false ] && [ "$SIMS_ONLY" = false ]; then

    MODES=("linear" "importance_only" "snr_only" "full")
    TOTAL=0
    DONE=0

    # Đếm số job: baseline + 4 FIS modes cho mỗi kênh
    [ "$RUN_AWGN" = true ] && TOTAL=$((TOTAL + 5))
    [ "$RUN_NOEQ" = true ] && TOTAL=$((TOTAL + 5))
    [ "$RUN_EQ" = true ]    && TOTAL=$((TOTAL + 5))

    echo ""
    echo "============================================================"
    echo "  PART 1 — TRAINING (${TOTAL} jobs)"
    echo "  SNR range: ${SNR_MIN} to ${SNR_MAX} dB"
    echo "  Warmstart: ${WARMSTART_CONTROLLER_EPOCHS} ep, lr=${FINETUNE_LR}"
    echo "============================================================"

    if [ "$RUN_AWGN" = true ]; then
        echo ""; echo "--- AWGN ---"
        DONE=$((DONE + 1)); run_baseline "awgn"
        for m in "${MODES[@]}"; do DONE=$((DONE + 1)); run_fis "$m" "awgn"; done
    fi

    if [ "$RUN_NOEQ" = true ]; then
        echo ""; echo "--- RAYLEIGH NO-EQ ---"
        DONE=$((DONE + 1)); run_baseline "noeq"
        for m in "${MODES[@]}"; do DONE=$((DONE + 1)); run_fis "$m" "noeq"; done
    fi

    if [ "$RUN_EQ" = true ]; then
        echo ""; echo "--- RAYLEIGH EQ ---"
        DONE=$((DONE + 1)); run_baseline "eq"
        for m in "${MODES[@]}"; do DONE=$((DONE + 1)); run_fis "$m" "eq"; done
    fi

    echo ""; echo "TRAINING COMPLETE"
fi

# ================================================================
#  PART 2 — DIAGNOSE
# ================================================================

if [ "$TRAIN_ONLY" = false ] && [ "$SIMS_ONLY" = false ]; then

    echo ""
    echo "============================================================"
    echo "  PART 2 — DIAGNOSE (SNR = ${SNR_DB} dB)"
    echo "============================================================"

    [ "$RUN_AWGN" = true ] && run_diag "awgn"
    [ "$RUN_NOEQ" = true ] && run_diag "noeq"
    [ "$RUN_EQ" = true ]    && run_diag "eq"

    echo ""; echo "DIAGNOSE COMPLETE"
    [ "$RUN_AWGN" = true ] && echo "  diag_awgn_snr${SNR_DB}/"
    [ "$RUN_NOEQ" = true ] && echo "  diag_noeq_snr${SNR_DB}/"
    [ "$RUN_EQ" = true ]    && echo "  diag_eq_snr${SNR_DB}/"
fi

# ================================================================
#  PART 3 — PAPER SIMS (PSNR/SSIM toàn bộ test set)
# ================================================================

if [ "$TRAIN_ONLY" = false ] && [ "$DIAG_ONLY" = false ]; then

    echo ""
    echo "============================================================"
    echo "  PART 3 — PAPER SIMS (PSNR/SSIM)"
    echo "============================================================"

    [ "$RUN_AWGN" = true ] && run_paper_sims "awgn"
    [ "$RUN_NOEQ" = true ] && run_paper_sims "noeq"
    [ "$RUN_EQ" = true ]    && run_paper_sims "eq"

    echo ""; echo "PAPER SIMS COMPLETE"
    [ "$RUN_AWGN" = true ] && echo "  paper_sims_awgn/"
    [ "$RUN_NOEQ" = true ] && echo "  paper_sims_noeq/"
    [ "$RUN_EQ" = true ]    && echo "  paper_sims_eq/"
fi

echo ""
echo "============================================================"
echo "  ALL DONE!"
echo "============================================================"
