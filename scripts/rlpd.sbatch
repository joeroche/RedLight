#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --job-name=streetcraft-v2
set -euo pipefail
# The launcher supplies the discovered partition, typed GPU, memory, tasks and time.
: "${STAGE3_ROOT:?}" "${STAGE3_PYTHON:?}" "${SLURM_JOB_ID:?}"
arm=$1
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/streetcraft-v2.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cd "$STAGE3_ROOT"
sha256sum --check source.sha256
tar -xf source.tar -C "$scratch"
export PYTHONPATH="$scratch/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$scratch"
"$STAGE3_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in Slurm allocation"; print(torch.cuda.get_device_name(), flush=True)'
"$STAGE3_PYTHON" -m streetcraft.train_ppo --sim v2 --store "$STAGE3_ROOT/graph" --node "$arm" --device cuda
