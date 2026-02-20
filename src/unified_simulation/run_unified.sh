#!/bin/bash
#SBATCH --job-name=unified_sim
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gr20001b
#SBATCH --array=0-0  # Default, update before running if multiple inputs

# Setup environment
mkdir -p logs
source /home/b/b37588/anaconda3/bin/activate

# Find Input Files
# Note: inputs/*.json might be empty if not generated yet.
files=(inputs/*.json)
count=${#files[@]}

if [ $count -eq 0 ]; then
    echo "No input files found in inputs/."
    exit 1
fi

# Get file for this task ID
# Handling the case where * was not expanded if no files exist (files[0] would be "inputs/*.json")
if [ ! -f "${files[0]}" ]; then
     echo "No input files found."
     exit 1
fi

id=$SLURM_ARRAY_TASK_ID

if [ $id -ge $count ]; then
    echo "Task ID $id out of range (max $((count-1)))"
    exit 0
fi

input_file=${files[$id]}
echo "Running simulation for $input_file (Task ID: $id)"

python3 unified_sim.py "$input_file"
