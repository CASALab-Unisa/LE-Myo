#!/usr/bin/env bash
# Inference on the NinaPro test repetitions (2 and 5) with every model saved in a folder by
# train_subject.py --save-model; writes <folder>/inference.csv and prints the mean over participants.
#   DATA=/path/to/data bash scripts/run_inference.sh models/DB7_intra_seed123
#   DATA=/path/to/data HEADS=emg bash scripts/run_inference.sh models/DB7_intra_seed123   # sEMG head only
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:?usage: run_inference.sh <folder with s<N>.pt>}; DATA=${DATA:-data}; HEADS=${HEADS:-mean}
CSV="$DIR/inference_$HEADS.csv"; rm -f "$CSV"
for M in $(ls "$DIR"/s*.pt | sort -V); do
  python inference/predict.py --model "$M" --data-root "$DATA" --heads $HEADS --device "${DEVICE:-auto}" --csv "$CSV" \
     | grep -E "accuracy|macro"
done
python - "$CSV" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
print(f"\n{len(d)} participants -> {sys.argv[1]}")
for c in [c for c in d.columns if c.startswith("accuracy") or c == "macro_f1"]:
    print(f"  {c:22s} {100 * d[c].mean():6.2f} %")
PY
