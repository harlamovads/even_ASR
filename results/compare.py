"""Сравнение моделей на одних и тех же клипах: CER и WER с 95% интервалами и разница с первой моделью.

    python results/compare.py results/finetune/w2vbert2_full_test_predictions.csv results/baseline/kazakova_w2vbert2_pakendorf_predictions.csv

Файлы: *_test_predictions.csv из ноутбука дообучения (ref, hyp) и *_predictions.csv из ноутбука бейзлайнов
(text, hyp_lab; берутся клипы теста). Метрика считается в упрощённом алфавите (ə→e, ǯ/ž→d, ɲ→n, v→w, без
апострофов), интервалы парным бутстрепом по клипам. Нужны только numpy и pandas.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

REDUCE = {"ə": "e", "v": "w", "ǯ": "d", "ž": "d", "ɲ": "n", "'": ""}


def reduce_lab(t):
    t = re.sub(r"[^\w\s']", " ", str(t).lower().replace("’", "'"))
    return re.sub(r"\s+", " ", "".join(REDUCE.get(c, c) for c in t)).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for k, y in enumerate(b, 1):
            cur.append(min(prev[k] + 1, cur[-1] + 1, prev[k - 1] + (x != y)))
        prev = cur
    return prev[-1]


def errors(path):
    d = pd.read_csv(path, keep_default_na=False)
    if "hyp_lab" in d:
        d = d[d["split"] == "test"].rename(columns={"text": "ref", "hyp_lab": "hyp"})
    ref, hyp = d["ref"].map(reduce_lab), d["hyp"].map(reduce_lab)
    out = pd.DataFrame({"ce": [lev(r, h) for r, h in zip(ref, hyp)], "cn": ref.str.len().values,
                        "we": [lev(r.split(), h.split()) for r, h in zip(ref, hyp)],
                        "wn": ref.str.split().str.len().values}, index=d["uid"].values)
    return out


def main(paths, n=10000):
    runs = {os.path.basename(p).replace("_test_predictions.csv", "").replace("_predictions.csv", ""): errors(p) for p in paths}
    ids = sorted(set.intersection(*(set(e.index) for e in runs.values())))
    print(f"общих клипов: {len(ids)}")
    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=n)
    first = None
    for name, e in runs.items():
        e = e.loc[ids]
        for m, (err, tot) in {"CER": ("ce", "cn"), "WER": ("we", "wn")}.items():
            point = 100 * e[err].sum() / e[tot].sum()
            boot = 100 * (weights @ e[err].values) / (weights @ e[tot].values)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line = f"{name:34s} {m} {point:5.1f}% [{lo:.1f}; {hi:.1f}]"
            if first and m in first:
                d = boot - first[m][1]
                line += f"   разница с первой {point - first[m][0]:+.1f} п. п. [{np.percentile(d, 2.5):+.1f}; {np.percentile(d, 97.5):+.1f}]"
            print(line)
            if name == next(iter(runs)):
                first = {**(first or {}), m: (point, boot)}

if __name__ == "__main__":
    main(sys.argv[1:])
