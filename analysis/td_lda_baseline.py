"""Handcrafted reference (Table V): time-domain sEMG features (MAV, WL, ZC, SSC; Hudgins et al.)
optionally with channel-wise ACC mean and standard deviation, and shrinkage LDA trained on the
labeled calibration repetitions of each participant.

    python analysis/td_lda_baseline.py --dataset DB7 --reps 1 --modalities emg,acc --out results/DB7_tdlda_M_B1.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score

from lemyo.data import DEFAULT_ROOT, DEFAULT_SUFFIX, N_SUBJECTS, h5_path, parse_subjects
from lemyo.engine import execution_vote


def td_features(x, thr=0.01):
    """x: (N, T, C) standardized sEMG -> (N, 4C): MAV, ZC, SSC, WL."""
    mav = np.abs(x).mean(axis=1)
    d = np.diff(x, axis=1)
    wl = np.abs(d).sum(axis=1)
    zc = ((x[:, :-1] * x[:, 1:] < 0) & (np.abs(d) >= thr)).sum(axis=1)
    ssc = ((d[:, :-1] * d[:, 1:] < 0) & ((np.abs(d[:, :-1]) >= thr) | (np.abs(d[:, 1:]) >= thr))).sum(axis=1)
    return np.concatenate([mav, zc, ssc, wl], axis=1).astype(np.float64)


def acc_features(a):
    return np.concatenate([a.mean(axis=1), a.std(axis=1)], axis=1).astype(np.float64)


def load(args, j, mod, split):
    with h5py.File(h5_path(args.data_root, args.dataset, args.data_suffix, mod, split, j), "r") as f:
        return f[mod.upper()][:], f["Label"][:], f["Rep"][:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--dataset", default="DB7")
    ap.add_argument("--data-suffix", default=DEFAULT_SUFFIX)
    ap.add_argument("--subjects", default="all")
    ap.add_argument("--reps", default="1", help="labeled repetitions: 1, 1,3, 1,3,4 or 1,3,4,6")
    ap.add_argument("--modalities", default="emg", help="emg (U) or emg,acc (M)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    reps = [int(r) for r in args.reps.split(",")]
    rows = []
    for j in parse_subjects(args.subjects, N_SUBJECTS[args.dataset]):
        feats = {}
        for split in ("Train", "Test"):
            parts = [load(args, j, m, split) for m in args.modalities.split(",")]
            X = np.concatenate([td_features(x) if m == "emg" else acc_features(x)
                                for (x, _, _), m in zip(parts, args.modalities.split(","))], axis=1)
            feats[split] = (X, parts[0][1], parts[0][2])
        (Xtr, ytr, rtr), (Xte, yte, rte) = feats["Train"], feats["Test"]
        keep = np.isin(rtr, reps)
        mu, sd = Xtr[keep].mean(0), Xtr[keep].std(0) + 1e-9
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit((Xtr[keep] - mu) / sd, ytr[keep])
        pred = lda.predict((Xte - mu) / sd)
        rows.append((j, float(np.mean(pred == yte)), float(f1_score(yte, pred, average="macro")),
                     execution_vote(pred, yte, rte)[0]))
        print("s%-2d  window %.2f %%  execution %.2f %%" % (j, 100 * rows[-1][1], 100 * rows[-1][3]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("subject,accuracy,macro_f1,accuracy_vote\n")
        f.writelines("%d,%.6f,%.6f,%.6f\n" % r for r in rows)
    a = np.array([r[1] for r in rows])
    print("%s %s B=%d: window %.2f %%, execution %.2f %% -> %s"
          % (args.dataset, args.modalities, len(reps), 100 * a.mean(), 100 * np.mean([r[3] for r in rows]), args.out))


if __name__ == "__main__":
    main()
