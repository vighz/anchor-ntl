#!/bin/bash
# anchor-ntl/slurm/variant_train.slurm — train one ANCHOR variant on Columbus (200 epochs,
# ~1 min/epoch on Pitzer) then score it: Columbus in-domain (cmvit_pub, 8,550 instances) and
# Paris zero-shot (track A, 6,750). 5 h requested; resumes from last.ckpt if resubmitted.
#SBATCH --account=<OSC_ACCOUNT>
#SBATCH --job-name=anv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=05:00:00
#SBATCH --output=<OSC_PROJECT_DIR>/fusion_prior/senseiver_knn_starter/anchor-ntl/logs/slurm_%x_%j.out
set -euo pipefail
: "${VARIANT:?}" "${SEED:?}"
module load pytorch/2.8.0
export PYTHONUSERBASE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/envs/fusion_prior_user
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter
cd $R/anchor-ntl
echo "[job] $SLURM_JOB_ID $VARIANT seed$SEED sha=$(cat .git_sha) $(date)"
python -m anchor_ntl.train.train_variant --variant "$VARIANT" --seed "$SEED" --gpu_device 0 --num_workers 6
for C in columbus paris; do
  python -m anchor_ntl.eval.track_a_zeroshot score --city $C --method anchor_$VARIANT --seed "$SEED" \
         --gpu 0 --runs $R/anchor-ntl/runs/variants
done
echo "[job] done $(date)"
