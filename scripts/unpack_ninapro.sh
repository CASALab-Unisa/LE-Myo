#!/usr/bin/env bash
# Unpack the per-subject NinaPro archives downloaded from https://ninapro.hevs.ch/ into the folder
# layout expected by preprocessing/preprocess_ninapro.py (README, "Datasets").
#   DATA=/path/to/data bash scripts/unpack_ninapro.sh DB7 ~/Downloads/ninapro_db7   # folder with the .zip files
# Works for DB2, DB3, DB6 and DB7; zips already unpacked are skipped.
set -euo pipefail
DB=${1:?usage: unpack_ninapro.sh DB2|DB3|DB6|DB7 <folder with the downloaded .zip files>}
SRC=${2:?folder with the .zip files}; DATA=${DATA:-data}
DEST="$DATA/Ninapro_$DB"; mkdir -p "$DEST"
shopt -s nullglob
for Z in "$SRC"/*.zip; do
  N=$(basename "$Z" .zip)
  if [ -d "$DEST/$N" ]; then echo "skip $N"; continue; fi
  echo "unzip $N"; unzip -q -o "$Z" -d "$DEST/$N"
done
echo "$(find "$DEST" -name 'S*_E*_A1.mat' | wc -l) .mat files under $DEST"
