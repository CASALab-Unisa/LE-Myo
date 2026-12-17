#!/usr/bin/env bash
# End-to-end check on a tiny SYNTHETIC dataset (no download, CPU, a few minutes).
# Accuracies are meaningless: the test only verifies that every step runs.
#   bash scripts/quick_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=quick_test_output; rm -rf "$OUT"; mkdir -p "$OUT"
D="$OUT/data"; C="--data-root $D --data-device cpu --epochs 2"

echo "== 1/6 synthetic data (3 participants, DB7 format)"
python preprocessing/make_synthetic_data.py --out "$D" --dataset DB7 --subjects 3

echo "== 2/6 population pre-training on participants 2-3"
python training/pretrain_population.py --data-root "$D" --dataset DB7 --subjects 2-3 --epochs 1 --out "$OUT/models/population/DB7_pre.pt"

echo "== 3/6 complete framework on participant 1 (initialization + kinematic regression + distillation)"
python training/train_subject.py --dataset DB7 --subjects 1 $C --pretrain-from "$OUT/models/population/DB7_pre.pt" \
       --kin-target glove --distill glove --save-preds "$OUT/preds/intra" --save-model "$OUT/models/intra" \
       --out "$OUT/results/intra.csv"

echo "== 4/6 personalization: B = 1 labeled repetition + 1 self-training round; linear probe; sEMG-only"
python training/train_subject.py --dataset DB7 --subjects 1 $C --pretrain-from "$OUT/models/population/DB7_pre.pt" \
       --train-reps 1 --self-train 1 --save-model "$OUT/models/B1_ST" --out "$OUT/results/B1_ST.csv"
python training/train_subject.py --dataset DB7 --subjects 1 $C --pretrain-from "$OUT/models/population/DB7_pre.pt" \
       --train-reps 1 --calib-mode head --out "$OUT/results/B1_probe.csv"
python training/train_subject.py --dataset DB7 --subjects 1 $C --modalities emg --train-reps 1 \
       --out "$OUT/results/B1_emg.csv"

echo "== 5/6 inference: three-head mean, sEMG head only, zero-shot and AdaBN with the population model"
python inference/predict.py --model "$OUT/models/intra/s1.pt" --data-root "$D" --out "$OUT/pred_intra.npz"
python inference/predict.py --model "$OUT/models/B1_ST/s1.pt" --data-root "$D" --heads emg
python inference/predict.py --model "$OUT/models/population/DB7_pre.pt" --data-root "$D" --subject 1
python inference/predict.py --model "$OUT/models/population/DB7_pre.pt" --data-root "$D" --subject 1 --adabn

echo "== 6/6 paired comparison"
python analysis/compare.py "$OUT/results/B1_ST.csv:$OUT/results/B1_probe.csv" --boot 1000
echo
echo "Training CSV (window accuracy must match the one printed by the first predict.py call):"
cat "$OUT/results/intra.csv"
echo "QUICK TEST PASSED"
