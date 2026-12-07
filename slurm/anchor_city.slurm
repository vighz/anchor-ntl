#!/bin/bash
# anchor-ntl/slurm/anchor_city.slurm — one Columbus-trained ANCHOR checkpoint in one other city.
#   MODE=zeroshot  score runs/anchor/$RUN/best.pt on CITY's track-A test (CMViT paper protocol);
#                  METHOD=anchor (Columbus normalisation, default) or anchor_distmatch (city norm)
#   MODE=finetune  fine-tune it on CITY (200 epochs, lr 2e-5 = CMViT's fine-tune lr, its
#                  1/5 of the training lr; lowest city-validation loss wins), then score that
# Submit with --export=ALL,MODE=..,RUN=<columbus run>,CITY=<city>,SEED=<k>[,METHOD=..] and set
# --time on the sbatch line (zero-shot 1.5 h; fine-tune Paris 4.5 h, Xi'an 5.5 h, Phoenix 7.5 h).
# A resubmitted fine-tune resumes from runs/anchor/<RUN>_ft_<CITY>/last.pt.
#SBATCH --account=<OSC_ACCOUNT>
#SBATCH --job-name=anchor_city
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=<OSC_PROJECT_DIR>/fusion_prior/senseiver_knn_starter/anchor-ntl/logs/slurm_%x_%j.out
set -euo pipefail
: "${MODE:?}" "${RUN:?}" "${CITY:?}" "${SEED:?}"
METHOD="${METHOD:-anchor}"
module load pytorch/2.8.0
export PYTHONUSERBASE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/envs/fusion_prior_user
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter/anchor-ntl
echo "[job] $SLURM_JOB_ID $MODE $RUN $CITY $METHOD sha=$(cat .git_sha) $(date)"
case "$MODE" in
zeroshot)
  TAG=$RUN; [ "$METHOD" = anchor ] || TAG="${RUN}_${METHOD#anchor_}"
  python -m anchor_ntl.eval.cmvit_test --method "$METHOD" --checkpoint "runs/anchor/$RUN/best.pt" \
         --city "$CITY" --gpu 0 --out "results/cmvit_test/$CITY/metrics_${TAG}.csv" ;;
finetune)
  FT="${RUN}_ft_${CITY}"
  python -m anchor_ntl.train.anchor_train --init "runs/anchor/$RUN/best.pt" --city "$CITY" \
         --seed "$SEED" --epochs 200 --lr 2e-5 --gpu 0 --run "$FT"
  python -m anchor_ntl.eval.cmvit_test --method anchor --checkpoint "runs/anchor/$FT/best.pt" \
         --city "$CITY" --gpu 0 --out "results/cmvit_test/$CITY/metrics_${FT}.csv" ;;
*) echo "MODE must be zeroshot or finetune"; exit 1 ;;
esac
echo "[job] done $(date)"
