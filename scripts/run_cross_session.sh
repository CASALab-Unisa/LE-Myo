#!/usr/bin/env bash
# Cross-session persistence of calibration on NinaPro DB6 (supplementary Sec. H-D, Table S25):
# leave-one-subject-out pre-training on all sessions of the other 9 participants, calibration on
# session 1 (B = 1: repetition 1; B = 2: repetitions 1 and 3), FT and FT + ST, evaluation on the same
# session (repetitions 2, 5, 7-12) and on the 9 later sessions without further adaptation.
#   DATA=/path/to/data bash scripts/run_cross_session.sh 1
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-1}; DATA=${DATA:-data}
case $B in 1) R=1; U=3,4,6;; 2) R=1,3; U=4,6;; *) echo "B must be 1 or 2"; exit 1;; esac
for j in $(seq 1 10); do
  ck=models/population/DB6_loso_s$j.pt
  [ -f $ck ] || python training/pretrain_population.py --data-root "$DATA" --dataset DB6 --data-suffix _all \
       --subjects $(seq 1 10 | awk -v j=$j '$1!=j' | paste -sd, -) --epochs ${PRE_EPOCHS:-20} --out $ck
  for V in FT ST; do
    X=""; [ $V = ST ] && X="--self-train 2 --st-reps $U"
    python training/train_subject.py --data-root "$DATA" --dataset DB6 --subjects $j --train-reps $R --epochs ${EPOCHS:-40} \
       --pretrain-from $ck $X --eval-per-rep --resume --save-model models/DB6_B${B}_$V --out results/DB6_B${B}_$V.csv
  done
done
python - $B <<'PY'
import sys, pandas as pd
b = sys.argv[1]

def weighted(x):           # window-level accuracy per participant, sessions weighted by window counts
    g = x.assign(correct=x.accuracy * x.windows).groupby("subject")[["correct", "windows"]].sum()
    return 100 * (g.correct / g.windows).mean()

for v in ("FT", "ST"):
    d = pd.read_csv(f"results/DB6_B{b}_{v}_perrep.csv").drop_duplicates(["subject", "rep"], keep="last")
    same, later = d[d.rep.isin([2, 5, 7, 8, 9, 10, 11, 12])], d[d.rep >= 100]
    print(f"DB6 B={b} {v}: same session {weighted(same):.1f} %, later sessions {weighted(later):.1f} % (window level)")
PY
