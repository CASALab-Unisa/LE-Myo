#!/usr/bin/env bash
# Smallest experiment on REAL data: NinaPro DB7, a few participants (default: participant 1).
# Preprocesses the .mat files, trains the complete framework (population initialization only if
# models/population/DB7_pre.pt exists) and evaluates the saved models on test repetitions 2 and 5.
#   DATA=/path/to/data bash scripts/demo_db7.sh
#   DATA=/path/to/data SUBJECTS=1-4 EPOCHS=5 bash scripts/demo_db7.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}; SUBJECTS=${SUBJECTS:-1}; SEED=${SEED:-123}; OUT=models/DB7_demo_seed$SEED
python preprocessing/preprocess_ninapro.py --data-root "$DATA" --dataset DB7 --subjects "$SUBJECTS"
INIT=""; [ -f models/population/DB7_pre.pt ] && INIT="--pretrain-from models/population/DB7_pre.pt"
python training/train_subject.py --data-root "$DATA" --dataset DB7 --subjects "$SUBJECTS" --epochs ${EPOCHS:-40} \
       --kin-target glove --distill glove $INIT --seed $SEED --save-model $OUT --out results/DB7_demo_seed$SEED.csv
DATA=$DATA bash scripts/run_inference.sh $OUT
