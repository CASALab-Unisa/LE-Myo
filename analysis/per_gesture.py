"""Per-exercise and per-gesture accuracy from the predictions saved with train_subject.py --save-preds
(supplementary Sec. C-C and Fig. S2). Per-exercise accuracy pools the windows of each participant;
per-gesture accuracy is the class recall, averaged over participants.

    python analysis/per_gesture.py preds/DB7_B1_FT preds/DB7_B1_ST --out results/DB7_per_gesture.csv
"""
import argparse
import glob
import os

import numpy as np

EXERCISES = {"B": (0, 17), "C": (17, 40), "D": (40, 49)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="folders with s<N>.npz written by --save-preds")
    ap.add_argument("--out", default="", help="optional CSV with the per-gesture recall of each folder")
    args = ap.parse_args()
    table = {}
    for folder in args.folders:
        files = sorted(glob.glob(os.path.join(folder, "s*.npz")))
        per_ex = {k: [] for k in EXERCISES}
        recall = []
        for f in files:
            z = np.load(f)
            y, p = z["y_test"].astype(int), z["probs"].astype(np.float32).argmax(1)
            for k, (a, b) in EXERCISES.items():
                m = (y >= a) & (y < b)
                if m.any():
                    per_ex[k].append(np.mean(p[m] == y[m]))
            n_cls = z["probs"].shape[1]
            recall.append([np.mean(p[y == c] == c) if (y == c).any() else np.nan for c in range(n_cls)])
        table[folder] = np.nanmean(np.array(recall), axis=0)
        print("%-40s %2d participants  " % (folder, len(files))
              + "  ".join("%s %.2f %%" % (k, 100 * np.mean(v)) for k, v in per_ex.items() if v))
    if args.out:
        n = max(len(v) for v in table.values())
        with open(args.out, "w") as f:
            f.write("gesture," + ",".join(os.path.basename(os.path.normpath(k)) for k in table) + "\n")
            for c in range(n):
                f.write("%d,%s\n" % (c + 1, ",".join("%.4f" % v[c] if c < len(v) else "" for v in table.values())))
        print("written", args.out)


if __name__ == "__main__":
    main()
