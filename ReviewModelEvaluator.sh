#!/bin/bash
#SBATCH --job-name=beast
#SBATCH --partition=lque           
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=ReviewsModelEvaluator.out
#SBATCH --error=ReviewsModelEvaluator.err
set -euo pipefail

source "$HOME/venvs/review-fraud-env/bin/activate"

REV_DIR=$(echo "$HOME"/Rev*)

echo "Using Rev directory: $REV_DIR"

cd "$REV_DIR"
echo "Current dir: $(pwd)"

DATA_ROOT="archive"
echo "Data root (relative): $DATA_ROOT"
echo "Starting fraud review experiments"

#python beast.py --data-root "$DATA_ROOT"
python Finalized.py --data-root "$DATA_ROOT"
echo "Job finished."

