#!/bin/bash
#SBATCH --job-name=prod_long
#SBATCH --partition=gr20001b
#SBATCH --time=24:00:00
#SBATCH --output=prod_long_%A_%a.log
#SBATCH --array=0-3

# Paths
ROOT_DIR="/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation"
INPUT_DIR="$ROOT_DIR/production/inputs"
FILES=($INPUT_DIR/*.json)
INPUT_FILE=${FILES[$SLURM_ARRAY_TASK_ID]}

echo "Starting Production Job $SLURM_ARRAY_TASK_ID"
echo "Input: $INPUT_FILE"

# Run Simulation
python3 "$ROOT_DIR/unified_sim.py" "$INPUT_FILE"

echo "Done."
