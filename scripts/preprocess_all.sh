#!/usr/bin/env bash
# Preprocess the NinaPro databases found under $DATA (README, "Datasets").
#   DATA=/path/to/data bash scripts/preprocess_all.sh             # DB7, DB2, DB3
#   DATA=/path/to/data bash scripts/preprocess_all.sh DB7 DB6     # selected databases
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data}
for DB in ${@:-DB7 DB2 DB3}; do
  echo "== $DB"
  if [ "$DB" = DB6 ]; then python preprocessing/preprocess_db6.py --data-root "$DATA"
  else python preprocessing/preprocess_ninapro.py --data-root "$DATA" --dataset "$DB" --extra glove; fi
done
echo "done: $DATA/<DB>_400_100_normx/"
