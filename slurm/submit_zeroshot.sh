#!/usr/bin/env bash
# anchor-ntl/slurm/submit_zeroshot.sh — run ON OSC (login node). 5 cities x 3 seeds = 15 jobs.
#   bash slurm/submit_zeroshot.sh smoke     # 1 job: paris seed 0
#   bash slurm/submit_zeroshot.sh all [--dry-run]
set -euo pipefail
cd ${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter/anchor-ntl
mkdir -p logs
DRY=""; [ "${2:-}" = "--dry-run" ] && DRY=echo
case "${1:-}" in
smoke) $DRY sbatch --cluster=pitzer --export=ALL,CITY=paris,SEED=0 slurm/ta_zeroshot.slurm ;;
all)   for c in phoenix dfw cairo paris xian; do for s in 0 1 2; do
         $DRY sbatch --cluster=pitzer --export=ALL,CITY=$c,SEED=$s slurm/ta_zeroshot.slurm
       done; done ;;
*) echo "usage: $0 smoke|all [--dry-run]"; exit 1 ;;
esac
