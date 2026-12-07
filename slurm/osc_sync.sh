#!/usr/bin/env bash
# anchor-ntl/slurm/osc_sync.sh — run LOCALLY.
#   bash slurm/osc_sync.sh push   anchor-ntl code (git archive of HEAD; refuses a dirty tree)
#                                 + frozen/ + the zero-shot city fields and prior banks -> OSC
#   bash slurm/osc_sync.sh pull   results/track_a CSVs + job logs <- OSC
# The rest of the workspace (fusion-prior-ablation-ntl scorer, ANCHOR checkpoints, Columbus
# data) is already on OSC from fusion-prior-ablation-ntl/slurm/osc_sync.sh. All transfers via <OSC_SFTP_HOST>.
set -euo pipefail
LOCAL=${WORKSPACE:?set WORKSPACE}/anchor-ntl
REMOTE=${OSC_PROJECT_DIR:?set OSC_PROJECT_DIR}/fusion_prior/senseiver_knn_starter/anchor-ntl
HOST=${OSC_SFTP_HOST:?set OSC_SFTP_HOST}
CITIES=(phoenix dfw cairo paris xian columbus)
cd "$LOCAL"
case "${1:-}" in
push)
  if [ -n "$(git status --porcelain)" ]; then
    echo "REFUSING: anchor-ntl has uncommitted changes — commit first:"; git status --short; exit 1
  fi
  sha=$(git rev-parse --short HEAD)
  ssh "$HOST" "mkdir -p $REMOTE"
  git archive --format=tar HEAD | ssh "$HOST" "tar -x -C $REMOTE && echo $sha > $REMOTE/.git_sha"
  echo "[sync] code @ $sha"
  DATA=()
  for c in "${CITIES[@]}"; do DATA+=(data_products/fields/$c data_products/priors/${c}__columbus); done
  DATA+=(data_products/exo/columbus)                    # static daytime layers (exo_layers.py)
  rsync -av --relative "${DATA[@]}" "$HOST:$REMOTE/"
  echo "[sync] push done"
  ;;
pull)
  mkdir -p results/track_a_osc logs_osc
  rsync -av "$HOST:$REMOTE/results/track_a/" results/track_a_osc/
  rsync -av "$HOST:$REMOTE/logs/" logs_osc/ || true
  ;;
*) echo "usage: $0 push|pull"; exit 1 ;;
esac
