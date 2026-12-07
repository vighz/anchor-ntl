#!/bin/bash
# anchor-ntl/slurm/ta_zeroshot.slurm — track A zero-shot scoring of ANCHOR (p30_ep200__attention,
# Columbus-trained checkpoint, min-val-loss) in one city, one seed. Inference only.
# Submitted by slurm/submit_zeroshot.sh with --export=ALL,CITY=<city>,SEED=<n>.
# Resources: 1 GPU, 8 cores, 1.5 h (retrieval model; up to ~2x the 6-17 min non-retrieval jobs).
# largest city (Phoenix, 14,150 instances) is ~16 min + a few min of loading.
#SBATCH --account=<OSC_ACCOUNT>
#SBATCH --job-name=ta0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=<OSC_PROJECT_DIR>/fusion_prior/senseiver_knn_starter/anchor-ntl/logs/slurm_%x_%j.out
set -euo pipefail
: "${CITY:?CITY not set}" "${SEED:?SEED not set}"
module load pytorch/2.8.0
export PYTHONUSERBASE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/envs/fusion_prior_user
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter
cd $R/anchor-ntl
echo "[job] $SLURM_JOB_ID $CITY seed$SEED on $(hostname) sha=$(cat .git_sha) $(date)"
python -m anchor_ntl.eval.track_a_zeroshot score --city "$CITY" --method anchor --seed "$SEED" \
       --gpu 0 --runs $R/fusion-prior-ablation-ntl/runs
echo "[job] done $(date)"
