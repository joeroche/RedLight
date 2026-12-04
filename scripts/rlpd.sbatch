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
"$STAGE3_PYTHON" -m streetcraft.packed_runner --root "$STAGE3_ROOT" --arms "${arms[@]}"
