#!/bin/bash
# anchor-ntl/slurm/ta_tests.slurm — inference-only zero-shot tests of the existing ANCHOR
# checkpoints (main retrieval model) in one city / seed. METHODS defaults to anchor_distmatch
# (ANCHOR with city normalisation); ~25-70 min like the plain zero-shot job; 1.5 h requested.
#SBATCH --account=<OSC_ACCOUNT>
#SBATCH --job-name=ta1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=<OSC_PROJECT_DIR>/fusion_prior/senseiver_knn_starter/anchor-ntl/logs/slurm_%x_%j.out
set -euo pipefail
: "${CITY:?}" "${SEED:?}"
module load pytorch/2.8.0
export PYTHONUSERBASE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/envs/fusion_prior_user
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter
cd $R/anchor-ntl
echo "[job] $SLURM_JOB_ID $CITY seed$SEED sha=$(cat .git_sha) $(date)"
for M in ${METHODS:-anchor_distmatch}; do
  python -m anchor_ntl.eval.track_a_zeroshot score --city "$CITY" --method $M --seed "$SEED" \
         --gpu 0 --runs $R/fusion-prior-ablation-ntl/runs
done
echo "[job] done $(date)"
