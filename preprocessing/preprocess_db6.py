"""NinaPro DB6 (10 participants, 7 grasps, 10 sessions over 5 days) for the cross-session evaluation
(supplementary Sec. H-D). Same processing as preprocess_ninapro.py, but each execution is windowed on
its own; 12 of the 14 electrodes are kept (8 ring + 4, i.e. sEMG columns 0-7 and 10-13) with their ACC.

    python preprocessing/preprocess_db6.py --data-root $DATA

Outputs, per participant j (Rep = session * 100 + repetition for sessions 2-10):
  DB6_400_100_normx/{EMG,ACC}Train/s<j>.h5   session 1, repetitions 1-12 (calibration + same-session test)
  DB6_400_100_normx/{EMG,ACC}Test/s<j>.h5    sessions 2-10 (later-session test)
  DB6_400_100_all/{EMG,ACC}Train/s<j>.h5     all 10 sessions (population pre-training)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np
from scipy import signal
from scipy.io import loadmat

from lemyo.data import DEFAULT_ROOT, parse_subjects

WIN, STRIDE = 400, 100
EMG_COLS = list(range(0, 8)) + list(range(10, 14))
ACC_COLS = list(range(0, 24)) + list(range(30, 42))
CLASSES = {1: 1, 3: 2, 4: 3, 6: 4, 9: 5, 10: 6, 11: 7}
SESSIONS = [(d, t) for d in range(1, 6) for t in (1, 2)]
B, A = signal.butter(4, [10 / 1000.0, 500 / 1000.0], btype="band")


def load_session(raw, j, d, t):
    m = loadmat(os.path.join(raw, "DB6_s%d_%s" % (j, "a" if d <= 3 else "b"), "S%d_D%d_T%d.mat" % (j, d, t)),
                variable_names=["emg", "acc", "restimulus", "rerepetition"])
    emg = np.asarray(m["emg"], np.float64)[:, EMG_COLS]
    acc = np.asarray(m["acc"], np.float32)[:, ACC_COLS]
    st = np.asarray(m["restimulus"]).reshape(-1).astype(int)
    rep = np.asarray(m["rerepetition"]).reshape(-1).astype(int)
    n = min(len(emg), len(acc), len(st), len(rep))
    return emg[:n], acc[:n], st[:n], rep[:n]


def windows_of(x):
    n = (len(x) - WIN) // STRIDE + 1
    return np.stack([x[i * STRIDE:i * STRIDE + WIN] for i in range(n)]).astype(np.float32)


def executions(emg, acc, st, rep):
    """Session-level band-pass filtering, per-execution sEMG z-score, windows per execution."""
    emg = signal.filtfilt(B, A, emg, axis=0)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(st) != 0) + 1, [len(st)]])
    E, Ac, L, R = [], [], [], []
    for b, e in zip(bounds[:-1], bounds[1:]):
        if st[b] == 0 or e - b < WIN:
            continue
        seg = emg[b:e]
        we, wa = windows_of((seg - seg.mean(0)) / (seg.std(0) + 1e-12)), windows_of(acc[b:e])
        E.append(we)
        Ac.append(wa)
        L.append(np.full(len(we), CLASSES[st[b]], np.int64))
        R.append(np.full(len(we), rep[b], np.int64))
    return np.concatenate(E), np.concatenate(Ac), np.concatenate(L), np.concatenate(R)


def write(folder, split, j, E, Ac, L, R):
    for mod, X in (("EMG", E), ("ACC", Ac)):
        d = os.path.join(folder, mod + split)
        os.makedirs(d, exist_ok=True)
        with h5py.File(os.path.join(d, "s%d.h5" % j), "w") as f:
            f.create_dataset(mod, data=X)
            f.create_dataset("Label", data=L)
            f.create_dataset("Rep", data=R)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--raw", default="", help="folder with DB6_s<j>_a/ and DB6_s<j>_b/ (default <data-root>/Ninapro_DB6)")
    ap.add_argument("--subjects", default="all")
    args = ap.parse_args()
    raw = args.raw or os.path.join(args.data_root, "Ninapro_DB6")
    out, out_all = (os.path.join(args.data_root, "DB6_400_100" + s) for s in ("_normx", "_all"))
    for j in parse_subjects(args.subjects, 10):
        t0 = time.perf_counter()
        per = [(k,) + executions(*load_session(raw, j, d, t)) for k, (d, t) in enumerate(SESSIONS, start=1)]
        write(out, "Train", j, *per[0][1:])
        later = [np.concatenate([p[i] for p in per[1:]]) for i in (1, 2, 3)]
        rep_later = np.concatenate([p[0] * 100 + p[4] for p in per[1:]])
        write(out, "Test", j, *later, rep_later)
        every = [np.concatenate([p[i] for p in per]) for i in (1, 2, 3)]
        write(out_all, "Train", j, *every, np.concatenate([p[0] * 100 + p[4] for p in per]))
        write(out_all, "Test", j, *(a[:WIN] for a in later), rep_later[:WIN])
        print("s%d: session 1 %d windows, sessions 2-10 %d (%.0f s)"
              % (j, len(per[0][3]), len(later[2]), time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
