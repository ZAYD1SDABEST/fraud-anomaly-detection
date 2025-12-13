#!/bin/bash
#SBATCH --job-name=abo_clip_eval_only
#SBATCH --output=finalized_CLIP_trainer_evaluator_output.txt
#SBATCH --error=finalized_CLIP_trainer_evaluator_error.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=END,FAIL

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

PY="$HOME/venvs/abo-py310/bin/python"

BASE_DIR=""
RUN_ROOT="run_2k"

mkdir -p "$RUN_ROOT" logs
cd "$BASE_DIR"

echo "Using python: $PY"
"$PY" -V || true
echo "[INFO] BASE_DIR : $BASE_DIR"
echo "[INFO] RUN_ROOT : $RUN_ROOT"

if [ ! -s "$RUN_ROOT/best.pt" ]; then
  echo "$RUN_ROOT/best.pt not found. You need a trained model first." >&2
  exit 1
fi


python abo_clip_all_in_one.py \
  --build-index \
  --make-splits \
  --train \
  --listings-dir abo/listings/metadata \
  --images-root  abo/images/original \
  --out-dir run_2k \
  --cap-train 60000 \
  --cap-val 1000 \
  --cap-test 1000 \
  --epochs 40 \
  --ema-decay 0.999 \
  --crop-mode center_zoom \
  --crop-scale 0.65
echo "Classification eval (TEST) WITHOUT SMOTE using existing best.pt"
python abo_clip_all_in_one.py \
  --eva-cls \
  --ckpt run_2k/best.pt \
  --out-dir run_2k \
  --splits-csv run_2k/abo_splits_seen.csv \
  --cls-backbone text \
  --cls-model cosine \
  --topk 5 \
  --no-cache
echo "cosine"
python abo_clip_all_in_one.py \
  --eval-cls \
  --ckpt run_2k/best.pt \
  --out-dir run_2k \
  --splits-csv run_2k/abo_splits_seen.csv \
  --cls-backbone text \
  --cls-model logreg \
  --topk 5 \
  --no-cache \
  --smote \
  --smote-target 350 \
  --smote-k 5 \
  --smote-per-real 0.0 \
  --smote-max-mult 5.0 \
  --smote-lam-low 0.2 \
  --smote-lam-high 0.8 \
  --smote-noise 0.01 \
  --crop-mode center_zoom \
  --crop-scale 0.65
echo "logreg + SMOTE"
python abo_clip_all_in_one.py \
  --eval-cls \
  --ckpt run_2k/best.pt \
  --out-dir run_2k \
  --splits-csv run_2k/abo_splits_seen.csv \
  --cls-backbone text \
  --cls-model logreg \
  --no-cache \
  --crop-mode center_zoom \
  --crop-scale 0.65
echo "logreg"
"$PY" "$BASE_DIR/abo_clip_all_in_one.py" \
  --eval-cls \
  --ckpt "$RUN_ROOT/best.pt" \
  --out-dir "$RUN_ROOT" \
  --cls-backbone image \
  --cls-model cosine \
  --no-cache

echo "Eval-only run complete."
python abo_clip_all_in_one.py \
  --eval-cls \
  --ckpt run_2k/best.pt \
  --out-dir run_2k \
  --cls-backbone text \
  --cls-model cosine \
  --topk 5 \
  --no-cache
echo "Uses embeddings"
