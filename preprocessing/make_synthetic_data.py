"""Tiny random dataset in the preprocessed NinaPro format, to check the pipeline without downloads.
Accuracies obtained on it are meaningless.

    python preprocessing/make_synthetic_data.py --out data_synthetic --dataset DB7 --subjects 3
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np

from lemyo.data import N_CLASSES

GLOVE_CH = {"DB7": 18, "DB2": 22, "DB3": 22}
REPS = {"Train": (1, 3, 4, 6), "Test": (2, 5)}


def windows(rng, n_classes, reps, per_rep, subject, glove_ch):
    t = np.arange(400) / 2000.0
    X, lab, rep = {"emg": [], "acc": [], "glove": []}, [], []
    for c in range(n_classes):
        acc_level = np.cos(np.arange(36) * (c + 1) / 7.0)
        glove_level = np.sin((c + 1) * np.arange(glove_ch) / 5.0)
        for r in reps:
            for _ in range(per_rep):
                wave = np.sin(2 * np.pi * (40 + 6 * c) * t + rng.uniform(0, 2 * np.pi))[:, None]
                X["emg"].append(wave * rng.uniform(0.5, 1.5, 12) + rng.normal(0, 1.0, (400, 12)) + 0.1 * subject)
                X["acc"].append(acc_level[None] + rng.normal(0, 0.3, (400, 36)))
                X["glove"].append(np.tile(glove_level, (400, 1)) + rng.normal(0, 0.1, (400, glove_ch)))
                lab.append(c + 1)
                rep.append(r)
    return {k: np.asarray(v, np.float32) for k, v in X.items()}, np.asarray(lab), np.asarray(rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--dataset", choices=sorted(GLOVE_CH), default="DB7")
    ap.add_argument("--subjects", type=int, default=3)
    ap.add_argument("--windows-per-rep", type=int, default=2)
    args = ap.parse_args()
    base = os.path.join(args.out, "%s_400_100_normx" % args.dataset)
    for j in range(1, args.subjects + 1):
        rng = np.random.default_rng(j)
        for split, reps in REPS.items():
            X, L, R = windows(rng, N_CLASSES[args.dataset], reps, args.windows_per_rep, j, GLOVE_CH[args.dataset])
            for m, arr in X.items():
                d = os.path.join(base, m.upper() + split)
                os.makedirs(d, exist_ok=True)
                with h5py.File(os.path.join(d, "s%d.h5" % j), "w") as f:
                    f.create_dataset(m.upper(), data=arr)
                    f.create_dataset("Label", data=L)
                    f.create_dataset("Rep", data=R)
    print("%d synthetic participants written to %s" % (args.subjects, base))


if __name__ == "__main__":
    main()
