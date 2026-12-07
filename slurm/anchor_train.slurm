#!/bin/bash
# anchor-ntl/slurm/anchor_train.slurm — train ANCHOR from scratch with the clean trainer
# (anchor_ntl.train.anchor_train, configs/anchor.yaml by default), then score its best
# checkpoint on CMViT's test (anchor_ntl.eval.cmvit_test, 8,550 cases).
# Submit with --export=ALL,SEED=<k>[,CONFIG=configs/variants/<name>.yaml]. 7 h requested
# (~4.5 h training + ~1 h scoring); a resubmission resumes from runs/anchor/<run>/last.pt.
#SBATCH --account=<OSC_ACCOUNT>
#SBATCH --job-name=anchor_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=07:00:00
#SBATCH --output=<OSC_PROJECT_DIR>/fusion_prior/senseiver_knn_starter/anchor-ntl/logs/slurm_%x_%j.out
set -euo pipefail
: "${SEED:?SEED not set}"
CONFIG="${CONFIG:-configs/anchor.yaml}"
module load pytorch/2.8.0
export PYTHONUSERBASE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/envs/fusion_prior_user
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter/anchor-ntl
RUN="$(basename "$CONFIG" .yaml)_clean_seed${SEED}"
echo "[job] $SLURM_JOB_ID $RUN config=$CONFIG sha=$(cat .git_sha) $(date)"
python -m anchor_ntl.train.anchor_train --config "$CONFIG" --seed "$SEED" --gpu 0 --run "$RUN"
python -m anchor_ntl.eval.cmvit_test --method anchor --checkpoint "runs/anchor/$RUN/best.pt" \
       --gpu 0 --out "results/cmvit_test/metrics_${RUN}.csv"
echo "[job] done $(date)"
