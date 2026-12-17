#!/usr/bin/env bash
# Label-efficient personalization of new users (Tables IV-VI): subject-disjoint population pre-training,
# full fine-tuning (FT) on B labeled repetitions, and FT + self-training (ST, 2 rounds, tau = 0.9)
# on the remaining unlabeled training repetitions.
#   DATA=/path/to/data bash scripts/run_personalization.sh DB7 1        # 5 folds, B = 1
#   DATA=/path/to/data bash scripts/run_personalization.sh DB2 2        # B = 2
#   DATA=/path/to/data INIT=DB2 bash scripts/run_personalization.sh DB3 1
# DB3 initialization (INIT): scratch | DB2 (all DB2 participants) | DB3 (leave-one-subject-out) | DB2DB3 (sequential)
set -euo pipefail
cd "$(dirname "$0")/.."
DB=${1:?usage: run_personalization.sh DB7|DB2|DB3 B}; B=${2:-1}; DATA=${DATA:-data}
case $B in 1) R=1;; 2) R=1,3;; 3) R=1,3,4;; 4) R=1,3,4,6;; *) echo "B must be 1-4"; exit 1;; esac
ST=""; [ $B -lt 4 ] && ST="--self-train 2"
C="--data-root $DATA --dataset $DB --epochs ${EPOCHS:-40} --train-reps $R --resume"
PRE="python training/pretrain_population.py --data-root $DATA --epochs ${PRE_EPOCHS:-20}"
others() { seq 1 $1 | awk -v a=$2 -v b=$3 '$1<a || $1>b' | paste -sd, -; }

run() {   # run <participants> <initialization flag or ""> <tag>
  python training/train_subject.py $C --subjects $1 $2 --save-model models/${DB}_B${B}_$3_FT --out results/${DB}_B${B}_$3_FT.csv
  [ -n "$ST" ] && python training/train_subject.py $C --subjects $1 $2 $ST --save-model models/${DB}_B${B}_$3_ST \
       --out results/${DB}_B${B}_$3_ST.csv
  return 0
}

if [ $DB = DB3 ]; then
  INIT=${INIT:-DB2}
  [ $INIT != scratch ] && [ $INIT != DB3 ] && { [ -f models/population/DB2_pre.pt ] || $PRE --dataset DB2 --out models/population/DB2_pre.pt; }
  for j in $(seq 1 11); do
    case $INIT in
      scratch) run $j "" scratch ;;
      DB2) run $j "--pretrain-from models/population/DB2_pre.pt" DB2 ;;
      DB3) ck=models/population/DB3_loso_s$j.pt; [ -f $ck ] || $PRE --dataset DB3 --subjects $(others 11 $j $j) --out $ck
           run $j "--pretrain-from $ck" DB3 ;;
      DB2DB3) ck=models/population/DB2DB3_loso_s$j.pt
           [ -f $ck ] || $PRE --dataset DB3 --subjects $(others 11 $j $j) --init-from models/population/DB2_pre.pt --out $ck
           run $j "--pretrain-from $ck" DB2DB3 ;;
    esac
  done
  TAG=$INIT
else
  if [ $DB = DB7 ]; then n=4; N=20; else n=8; N=40; fi
  for k in 0 1 2 3 4; do
    a=$((k*n+1)); b=$((k*n+n)); ck=models/population/${DB}_pre_fold$k.pt
    [ -f $ck ] || $PRE --dataset $DB --subjects $(others $N $a $b) --out $ck
    run $a-$b "--pretrain-from $ck" sameDB
  done
  TAG=sameDB
fi
python - $DB $B $TAG <<'PY'
import sys, os, pandas as pd
db, b, tag = sys.argv[1:]
for v in ("FT", "ST"):
    f = f"results/{db}_B{b}_{tag}_{v}.csv"
    if os.path.exists(f):
        d = pd.read_csv(f).drop_duplicates("subject", keep="last")
        print(f"{db} B={b} {tag} {v}: window {100*d.accuracy.mean():.2f} %, execution {100*d.accuracy_vote.mean():.2f} % ({len(d)} participants)")
PY
