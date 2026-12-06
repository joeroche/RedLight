#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --job-name=streetcraft-v2
set -euo pipefail
# The launcher supplies the discovered partition, typed GPU count, memory and time.
: "${STAGE3_ROOT:?}" "${STAGE3_PYTHON:?}" "${SLURM_JOB_ID:?}"
arms=("$@")
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/streetcraft-v2.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cd "$STAGE3_ROOT"
sha256sum --check source.sha256
tar -xf source.tar -C "$scratch"
export MUJOCO_GL=egl
export PYTHONPATH="$scratch/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$scratch"
"$STAGE3_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in Slurm allocation"; print(torch.cuda.get_device_name(), flush=True)'
pids=()
IFS=',' read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?Slurm GPU visibility missing}"
slot=0
for arm in "${arms[@]}"; do
  gpu="${allocated_gpus[$((slot % ${#allocated_gpus[@]}))]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$STAGE3_PYTHON" -m streetcraft.train_ppo --sim v2 --store "$STAGE3_ROOT/graph" --node "$arm" --device cuda > "$STAGE3_ROOT/${arm}-${SLURM_JOB_ID}.worker.log" 2>&1 &
  pids+=("$!")
  slot=$((slot+1))
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
