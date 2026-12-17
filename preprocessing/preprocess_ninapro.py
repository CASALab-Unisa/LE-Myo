"""NinaPro DB2, DB3 and DB7: raw .mat files -> 200-ms windows in HDF5 (paper Sec. III-B).

Per participant: exercises concatenated and truncated to a common length; sEMG band-pass filtered
(Butterworth, order 4, 10-500 Hz, zero-phase filtfilt) on the whole recording; gesture executions
from restimulus / rerepetition (rest excluded); each sEMG channel z-scored within each execution
(Eq. 1, zero-variance channels -> 0); ACC kept raw; training (1, 3, 4, 6) and test (2, 5) repetitions
of each gesture concatenated separately and cut into 400-sample windows with a 100-sample stride.
DB3: missing values (electrodes and glove channels not recorded) are stored as 0.

    python preprocessing/preprocess_ninapro.py --data-root $DATA --dataset DB7 --extra glove

Output: <data-root>/<DB>_400_100_normx/{EMG,ACC,GLOVE}{Train,Test}/s<j>.h5 with datasets
EMG (N, 400, 12), ACC (N, 400, 36), GLOVE (N, 400, 18 or 22), Label (1-based) and Rep.
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np
from scipy import signal
from scipy.io import loadmat

from lemyo.data import DEFAULT_ROOT, parse_subjects

TRAIN_REPS, TEST_REPS = (1, 3, 4, 6), (2, 5)
WIN, STRIDE = 400, 100

CFG = {
    "DB2": dict(n_subj=40, n_class=49, exercises=(1, 2, 3), subj_dir="Ninapro_DB2/DB2_s{j}"),
    "DB3": dict(n_subj=11, n_class=49, exercises=(1, 2, 3), subj_dir="Ninapro_DB3/DB3_s{j}"),
    "DB7": dict(n_subj=20, n_class=40, exercises=(1, 2), subj_dir="Ninapro_DB7/Subject_{j}"),
}


def mat_path(root, dataset, j, e):
    """S<j>_E<e>_A1.mat in the standard layout, otherwise anywhere below <root>/Ninapro_<DB>/."""
    name = "S%d_E%d_A1.mat" % (j, e)
    path = os.path.join(root, CFG[dataset]["subj_dir"].format(j=j), name)
    if os.path.exists(path):
        return path
    hits = sorted(glob.glob(os.path.join(root, "Ninapro_" + dataset, "**", name), recursive=True))
    if not hits:
        raise FileNotFoundError("%s not found under %s/Ninapro_%s/" % (name, root, dataset))
    return hits[0]


def load_subject(root, dataset, j, exercises, extra):
    """sEMG, ACC, restimulus, rerepetition and extra modalities, exercises concatenated.
    An extra modality missing from an exercise (DB2: no glove in exercise D) is filled with NaN."""
    parts = []
    for e in exercises:
        mat = loadmat(mat_path(root, dataset, j, e))
        n = min(len(mat["emg"]), len(mat["acc"]), len(mat["restimulus"]), len(mat["rerepetition"]))
        parts.append(dict(emg=np.asarray(mat["emg"][:n], np.float64), acc=np.asarray(mat["acc"][:n], np.float64),
                          stim=np.asarray(mat["restimulus"][:n]).reshape(-1).astype(np.int64),
                          rep=np.asarray(mat["rerepetition"][:n]).reshape(-1).astype(np.int64),
                          **{k: (np.asarray(mat[k][:n], np.float32) if k in mat else n) for k in extra}))
        del mat
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("emg", "acc", "stim", "rep")}
    for k in extra:
        width = next(p[k].shape[1] for p in parts if not isinstance(p[k], int))
        out[k] = np.concatenate([np.full((p[k], width), np.nan, np.float32) if isinstance(p[k], int) else p[k]
                                 for p in parts])
    return out


def bandpass_emg(emg, fs=2000, band=(10, 500), order=4):
    nyq = 0.5 * fs
    b, a = signal.butter(order, [band[0] / nyq, band[1] / nyq], btype="band")
    return signal.filtfilt(b, a, emg, axis=0)


def segment_boundaries(stim, n_class):
    """(begin, end) of each constant-restimulus segment; the last segment ends at len - 1."""
    change = np.flatnonzero(np.diff(stim) != 0) + 1
    stop = np.flatnonzero(stim == n_class + 1)
    limit = stop[0] if len(stop) else len(stim) - 1
    bounds = [0] + [int(c) for c in change if c < limit] + [int(limit)]
    return list(zip(bounds[:-1], bounds[1:]))


def repair_repetitions(segments, rep):
    """Twelve alternating active/rest segments per gesture: assigns the expected repetition index
    when the released one differs (supplementary Sec. B-B)."""
    rep = rep.copy()
    for count, (b, e) in enumerate(segments):
        expected = (count % 12) // 2 + 1
        if rep[b] != expected or len(np.unique(rep[b:e])) != 1:
            rep[b:e] = expected
    return rep


def reference_acc_to_rest(acc, segments, stim):
    """Rest-referenced ACC (Table S22): subtracts from each gesture the channel means of the
    preceding rest segment (the following one for the first gesture)."""
    acc = acc.copy()
    prev_rest, pending = None, []
    for b, e in segments:
        if stim[b] == 0:
            prev_rest = (b, e)
            for pb, pe in pending:
                acc[pb:pe] -= acc[b:e].mean(axis=0, keepdims=True)
            pending = []
        elif prev_rest is None:
            pending.append((b, e))
        else:
            acc[b:e] -= acc[prev_rest[0]:prev_rest[1]].mean(axis=0, keepdims=True)
    return acc


def windows_of(frames):
    n = (len(frames) - WIN) // STRIDE + 1
    return np.stack([frames[k * STRIDE:k * STRIDE + WIN] for k in range(n)])


def process_subject(args, out_dir, j, extra, exercises, norm_reps):
    cfg = CFG[args.dataset]
    t0 = time.perf_counter()
    d = load_subject(args.data_root, args.dataset, j, exercises or cfg["exercises"], extra)
    emg, acc, stim = bandpass_emg(d["emg"]), d["acc"], d["stim"]
    segments = segment_boundaries(stim, cfg["n_class"])
    rep = repair_repetitions(segments, d["rep"])
    if args.acc_ref == "rest":
        acc = reference_acc_to_rest(acc, segments, stim)
    if norm_reps:
        # fixed statistics (Table S23): gesture samples of the given repetitions, all exercises
        mask = np.zeros(len(stim), dtype=bool)
        for b, e in segments:
            if stim[b] != 0 and rep[b] in norm_reps:
                mask[b:e] = True
        mu_fix, sd_fix = emg[mask].mean(axis=0, keepdims=True), emg[mask].std(axis=0, keepdims=True)

    per_stim = {"train": {}, "test": {}}
    for b, e in segments:
        s, r = int(stim[b]), int(rep[b])
        if s == 0 or r not in TRAIN_REPS + TEST_REPS:
            continue
        seg = emg[b:e]
        mu, sd = (mu_fix, sd_fix) if norm_reps else (seg.mean(axis=0, keepdims=True), seg.std(axis=0, keepdims=True))
        with np.errstate(invalid="ignore", divide="ignore"):
            seg = np.nan_to_num((seg - mu) / sd)       # zero-variance (missing) electrodes -> 0
        split = "train" if r in TRAIN_REPS else "test"
        per_stim[split].setdefault(s, []).append(
            (seg.astype(np.float32), acc[b:e].astype(np.float32), np.full(e - b, r, np.int16))
            + tuple(d[k][b:e] for k in extra))

    for split in ("train", "test"):
        arrays = {"EMG": [], "ACC": [], "Label": [], "Rep": [], **{k.upper(): [] for k in extra}}
        for s in sorted(per_stim[split]):
            parts = per_stim[split][s]
            seg_e = np.concatenate([p[0] for p in parts])
            if len(seg_e) < WIN:
                continue
            arrays["EMG"].append(windows_of(seg_e))
            acc_w = windows_of(np.concatenate([p[1] for p in parts]))
            arrays["ACC"].append(np.nan_to_num(acc_w) if args.dataset == "DB3" else acc_w)
            n = len(arrays["EMG"][-1])
            arrays["Label"].append(np.full(n, s, np.int64))
            arrays["Rep"].append(np.concatenate([p[2] for p in parts])[np.arange(n) * STRIDE])
            for i, k in enumerate(extra):
                w = windows_of(np.concatenate([p[3 + i] for p in parts]))
                arrays[k.upper()].append(np.nan_to_num(w) if args.dataset == "DB3" else w)
        arrays = {k: np.concatenate(v) for k, v in arrays.items()}
        for mod in ["EMG", "ACC"] + [k.upper() for k in extra]:
            folder = os.path.join(out_dir, mod + split.capitalize())
            os.makedirs(folder, exist_ok=True)
            with h5py.File(os.path.join(folder, "s%d.h5" % j), "w") as f:
                f.create_dataset(mod, data=arrays[mod])
                f.create_dataset("Label", data=arrays["Label"])
                f.create_dataset("Rep", data=arrays["Rep"])
        print("s%-2d %-5s %6d windows" % (j, split, len(arrays["Label"])), flush=True)
    print("s%-2d done (%.1f min)" % (j, (time.perf_counter() - t0) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT, help="folder containing Ninapro_<DB>/ (output goes here too)")
    ap.add_argument("--dataset", choices=sorted(CFG), default="DB7")
    ap.add_argument("--subjects", default="all")
    ap.add_argument("--extra", default="glove",
                    help="extra .mat signals to store, comma-separated (glove; DB7 also gyro, mag); '' for none")
    ap.add_argument("--exercises", default="", help="only these exercises, e.g. 1,2 (DB2 B+C); suffix _ex12")
    ap.add_argument("--emg-norm", choices=("execution", "fixed"), default="execution",
                    help="execution: z-score per execution (paper); fixed: per-participant statistics (Table S23)")
    ap.add_argument("--norm-reps", default="1,3,4,6",
                    help="with --emg-norm fixed: repetitions used for the statistics (1,3,4,6 = All, 1 = Labeled)")
    ap.add_argument("--acc-ref", choices=("", "rest"), default="", help="rest: rest-referenced ACC (Table S22)")
    args = ap.parse_args()

    extra = tuple(m for m in args.extra.split(",") if m)
    exercises = tuple(int(e) for e in args.exercises.split(",")) if args.exercises else None
    norm_reps = tuple(int(r) for r in args.norm_reps.split(",")) if args.emg_norm == "fixed" else ()
    suffix = "_norm" if not norm_reps else "_fixnorm" + ("" if norm_reps == TRAIN_REPS else "-r" + "".join(map(str, norm_reps)))
    suffix += ("x" if extra else "") + ("r" if args.acc_ref == "rest" else "") \
        + ("_ex" + "".join(map(str, exercises)) if exercises else "")
    out_dir = os.path.join(args.data_root, "%s_400_100%s" % (args.dataset, suffix))
    subjects = parse_subjects(args.subjects, CFG[args.dataset]["n_subj"])
    print("%s -> %s, participants %s" % (args.dataset, out_dir, subjects), flush=True)
    for j in subjects:
        process_subject(args, out_dir, j, extra, exercises, norm_reps)


if __name__ == "__main__":
    main()
