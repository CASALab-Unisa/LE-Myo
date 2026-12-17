#!/usr/bin/env bash
# Intra-subject recognition with the complete framework (Tables II and III): population pre-training
# on all participants, then per-participant training with auxiliary heads, kinematic regression and
# distillation, for the three seeds of the paper.
#   DATA=/path/to/data bash scripts/run_intra.sh DB7          # DB7, DB2 or DB3
#   DATA=/path/to/data SEEDS="123" bash scripts/run_intra.sh DB2
set -euo pipefail
cd "$(dirname "$0")/.."
DB=${1:?usage: run_intra.sh DB7|DB2|DB3}; DATA=${DATA:-data}; SEEDS=${SEEDS:-"123 7 11"}
[ -f models/population/${DB}_pre.pt ] || python training/pretrain_population.py --data-root "$DATA" --dataset $DB \
     --epochs ${PRE_EPOCHS:-20} --out models/population/${DB}_pre.pt
for S in $SEEDS; do
  python training/train_subject.py --data-root "$DATA" --dataset $DB --epochs ${EPOCHS:-40} \
     --pretrain-from models/population/${DB}_pre.pt --kin-target glove --distill glove --seed $S --resume \
     --save-preds preds/${DB}_intra_seed$S --save-model models/${DB}_intra_seed$S --out results/${DB}_intra_seed$S.csv
done
python - "$DB" $SEEDS <<'PY'
import sys, pandas as pd
db, seeds = sys.argv[1], sys.argv[2:]
d = pd.concat([pd.read_csv(f"results/{db}_intra_seed{s}.csv").set_index("subject").accuracy.rename(s) for s in seeds], axis=1)
m = 100 * d.mean(1)
print(f"{db} complete framework, seeds {', '.join(seeds)}: {m.mean():.2f} +/- {m.std():.2f} % (mean over seeds per participant)")
PY
