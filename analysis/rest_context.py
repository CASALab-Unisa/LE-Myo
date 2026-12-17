"""Gesture-associated context in the rest periods (supplementary Sec. H-A): a per-participant
shrinkage LDA predicts the NEXT gesture from the central half of each rest segment (>= 400 samples),
using channel means (inertial, CyberGlove) or RMS (sEMG). Training: rests before repetitions
1, 3, 4, 6; test: before 2 and 5. Reads the raw NinaPro DB7 .mat files.

    python analysis/rest_context.py --data-root $DATA --subjects 1-20
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lemyo.data import DEFAULT_ROOT, parse_subjects
from preprocessing.preprocess_ninapro import mat_path

TRAIN_REPS, TEST_REPS = (1, 3, 4, 6), (2, 5)
SENSORS = ("mag", "glove", "acc", "emg", "gyro")


def rest_features(paths):
    feats, labels, reps = {s: [] for s in SENSORS}, [], []
    for path in paths:
        m = loadmat(path, variable_names=list(SENSORS) + ["restimulus", "rerepetition"])
        stim, rep = m["restimulus"].reshape(-1), m["rerepetition"].reshape(-1)
        bounds = np.r_[0, np.flatnonzero(np.diff(stim) != 0) + 1, len(stim)]
        for i in range(len(bounds) - 2):
            b, e = bounds[i], bounds[i + 1]
            if stim[b] != 0 or stim[e] == 0 or e - b < 400 or int(rep[e]) not in TRAIN_REPS + TEST_REPS:
                continue
            lo, hi = b + (e - b) // 4, e - (e - b) // 4
            for s in SENSORS:
                x = np.asarray(m[s][lo:hi], np.float64)
                feats[s].append(np.sqrt((x ** 2).mean(axis=0)) if s == "emg" else x.mean(axis=0))
            labels.append(int(stim[e]))
            reps.append(int(rep[e]))
    return {s: np.array(v) for s, v in feats.items()}, np.array(labels), np.array(reps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT, help="folder containing Ninapro_DB7/")
    ap.add_argument("--subjects", default="all")
    args = ap.parse_args()
    res = {s: [] for s in SENSORS}
    for j in parse_subjects(args.subjects, 20):
        F, y, r = rest_features([mat_path(args.data_root, "DB7", j, e) for e in (1, 2)])
        tr, te = np.isin(r, TRAIN_REPS), np.isin(r, TEST_REPS)
        for s in SENSORS:
            clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
            res[s].append(np.mean(clf.fit(F[s][tr], y[tr]).predict(F[s][te]) == y[te]))
        print("s%-2d  " % j + "  ".join("%s %5.1f %%" % (s, 100 * res[s][-1]) for s in SENSORS), flush=True)
    print("\nNext-gesture accuracy from rest alone (chance 2.5 %):")
    for s in SENSORS:
        print("   %-6s %5.1f %%" % (s, 100 * np.mean(res[s])))


if __name__ == "__main__":
    main()
