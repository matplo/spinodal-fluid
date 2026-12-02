#!/usr/bin/env bash
# Template: Slurm array of dataset-pipeline tasks (WP10d, docs/pipeline.md Sect. 7). NOT RUN (no Slurm cluster was available for this package).
# Submit:  sbatch --array=0-3 tools/pipeline/slurm_array.sh        (then, after all tasks: sbatch --dependency=afterok:<id> with MERGE=1)
#SBATCH --job-name=spf_pipeline
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
set -eo pipefail
: "${SPF_SRC:?repository root}"; : "${SCENARIO:?scenario json}"; : "${SPF_BIN:?build directory with spf_collide}"; : "${SHARED:?shared output directory}"
: "${PYTHON:=python3}"; : "${N_TASKS:=${SLURM_ARRAY_TASK_COUNT:-1}}"; I=${SLURM_ARRAY_TASK_ID:-0}
export OMP_PROC_BIND=false
if [ -n "${MERGE:-}" ]; then
  "$PYTHON" "$SPF_SRC/tools/pipeline/run_units.py" "$SCENARIO" --work "$SHARED/merge" --units-dir "$SHARED/units" --out "$SHARED/dataset" --bin "$SPF_BIN" --merge-only
  exit 0
fi
"$PYTHON" "$SPF_SRC/tools/pipeline/run_units.py" "$SCENARIO" --work "$SHARED/work/task_$I" --units-dir "$SHARED/units" --out "$SHARED/dataset" \
    --bin "$SPF_BIN" --gpus 0,1,2,3 --fluid-per-gpu 2 --sampler-threads 8 --task-index "$I" --task-count "$N_TASKS" --monitor
