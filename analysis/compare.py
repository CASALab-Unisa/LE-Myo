"""Paired participant-level comparisons as in the paper (Sec. IV-C, supplementary Sec. I):
mean difference, 95 % bootstrap confidence interval (100,000 resamples), n+/n-/n0, exact two-sided
Wilcoxon signed-rank test (zero differences excluded, midranks for ties) and Holm-Bonferroni
correction across all the comparisons given in one call.

    python analysis/compare.py results/DB7_B1_ST.csv:results/DB7_B1_FT.csv \
                               results/DB2_B1_ST.csv:results/DB2_B1_FT.csv --metric accuracy

Each argument A.csv:B.csv tests A - B on the participants present in both files.
"""
import argparse
from fractions import Fraction

import numpy as np
import pandas as pd


def wilcoxon_exact(d):
    """Exact two-sided p-value of the signed-rank statistic, conditional on the observed ranks."""
    d = np.asarray([x for x in d if x != 0], dtype=object)
    if len(d) == 0:
        return 1.0
    a = np.abs(d.astype(float))
    order = np.argsort(a)
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):                                   # midranks for ties
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r2 = (2 * ranks).astype(int)                        # integer doubled ranks
    total = int(r2.sum())
    dist = np.zeros(total + 1, dtype=object)
    dist[0] = 1
    for r in r2:                                        # distribution of the positive-rank sum
        dist = dist + np.concatenate([np.zeros(r, dtype=object), dist[:len(dist) - r]])
    w = int(r2[np.array([x > 0 for x in d])].sum())
    n_perm = 2 ** len(r2)
    lower, upper = Fraction(int(dist[:w + 1].sum()), n_perm), Fraction(int(dist[w:].sum()), n_perm)
    return float(min(1, 2 * min(lower, upper)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="A.csv:B.csv (difference A - B)")
    ap.add_argument("--metric", default="accuracy", help="CSV column: accuracy, accuracy_vote, macro_f1, ...")
    ap.add_argument("--boot", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for pair in args.pairs:
        fa, fb = pair.split(":")
        a = pd.read_csv(fa).drop_duplicates("subject", keep="last").set_index("subject")[args.metric]
        b = pd.read_csv(fb).drop_duplicates("subject", keep="last").set_index("subject")[args.metric]
        common = a.index.intersection(b.index)
        d = 100 * (a[common].values - b[common].values)
        boot = np.random.default_rng(args.seed).choice(d, (args.boot, len(d))).mean(1)
        rows.append(dict(comparison="%s - %s" % (fa, fb), n=len(d), delta=d.mean(),
                         ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                         pos=int((d > 0).sum()), neg=int((d < 0).sum()), zero=int((d == 0).sum()),
                         p=wilcoxon_exact(np.round(d, 9))))
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
        print("%s\n   n=%d  delta %+.2f pp  95%% CI [%+.2f, %+.2f]  n+/n-/n0 %d/%d/%d  p %.3g  p_Holm %.3g"
              % (r["comparison"], r["n"], r["delta"], r["ci_low"], r["ci_high"], r["pos"], r["neg"], r["zero"],
                 r["p"], ph))


if __name__ == "__main__":
    main()
