#!/bin/bash
#SBATCH --job-name=testmodel
#SBATCH --output=output.txt
#SBATCH --error=error.txt
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

module purge
module load python3/3.8.8

source ~/SeniorProject/venv/bin/activate

echo "Starting script..."
python3 glovemodel.py
