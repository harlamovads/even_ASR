"""Choose one location per example, document by document.

1. Global search of every example over all parts of its session (both models).
2. Anchors: long examples with a near-perfect, unambiguous match of our model.
   Anchors that break the document order are dropped (longest non-decreasing subsequence).
3. Timed examples: search in a window around the document time (interval +-8 s, point -30/+90 s);
   untimed: search between the neighbouring anchors (+-30 s), or globally if there are none.
4. For the chosen span: cost of both models (w2v from the search, fa from a +-1.5 s window search).

Usage: python v2_place.py <examples.csv> <em_dir> <out.csv> [--hide-times] [rid ...]
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from search import (  # noqa: E402
    FA_BLANK,
    FA_STEP,
    W2V_STEP,
    W2VTok,
    cost_matrix,
    fa_tokens,
    search,
)

VOCAB = (os.environ.get("EVE_VOCAB") or __import__("huggingface_hub").hf_hub_download("Futyn-Maker/even-asr-w2v-bert-2.0", "vocab.json"))
ANCHOR_COST, ANCHOR_L, ANCHOR_MARGIN = 0.3, 10, 0.25
SLACK = 30.0
CTX_PENALTY = 0.3


class Session:
    def __init__(self, rids, em_dir):
        self.rids = rids
        self.c = []
        for rid in rids:
            d = np.load(os.path.join(em_dir, rid + ".npz"))
            self.c.append((cost_matrix(d["w2v"]), cost_matrix(d["fa"])))
        self.dur = [c[1].shape[0] * FA_STEP for c in self.c]
        # frames where our model hears a letter (not blank, not word boundary)
        self.act = []
        for cw, _ in self.c:
            am = cw.argmin(1)  # cost 0 = model's own best label
            self.act.append(((am != TOK.blank) & (am != TOK.sep)).astype(np.float32))

    def find(self, model, ys, ranges, k):
        """ranges: list of (part, t_lo, t_hi) seconds. Returns [(part, s, e, cost/L)] sorted."""
        m = 0 if model == "w2v" else 1
        step = W2V_STEP if model == "w2v" else FA_STEP
        blank = TOK.blank if model == "w2v" else FA_BLANK
        L = max(1, len(ys))
        out = []
        for part, lo, hi in ranges:
            lo_f, hi_f = (
                int(max(0.0, lo) / step),
                int(min(hi, self.dur[part]) / step) + 1,
            )
            out += [
                (part, s * step, (e + 1) * step, c / L)
                for s, e, c in search(self.c[part][m], ys, blank, k=k, lo=lo_f, hi=hi_f)
            ]
        if model == "w2v" and CTX_PENALTY > 0:
            out = [(p, s0, e0, c + CTX_PENALTY * self.ctx(p, s0, e0), c) for p, s0, e0, c in out]
            out.sort(key=lambda x: x[3])
            return [(p, s0, e0, raw) for p, s0, e0, _, raw in out]
        return sorted(out, key=lambda x: x[3])

    def ctx(self, part, s, e):
        """Share of 'letter' frames in the 0.5 s before plus in the 0.5 s after a span (0..2)."""
        a = self.act[part]
        i0, i1 = int(s / W2V_STEP), int(e / W2V_STEP)
        n = int(0.5 / W2V_STEP)
        before = a[max(0, i0 - n):i0]
        after = a[i1:i1 + n]
        return (before.mean() if len(before) else 0.0) + (after.mean() if len(after) else 0.0)

    def all_ranges(self):
        return [(p, 0.0, d) for p, d in enumerate(self.dur)]

    def between(self, a, b):
        """Ranges from position a=(part, t) - SLACK to b=(part, t) + SLACK."""
        pa, ta = a if a else (0, 0.0)
        pb, tb = b if b else (len(self.dur) - 1, self.dur[-1])
        ta, tb = ta - SLACK, tb + SLACK
        if pa == pb:
            return [(pa, ta, tb)] if tb > ta else [(pa, tb - 2 * SLACK, ta + 2 * SLACK)]
        if pa > pb:
            return self.all_ranges()
        return (
            [(pa, ta, self.dur[pa])]
            + [(p, 0.0, self.dur[p]) for p in range(pa + 1, pb)]
            + [(pb, 0.0, tb)]
        )


def lis(items):
    """Longest non-decreasing subsequence of keys; items = [(idx, key)]."""
    n = len(items)
    if not n:
        return set()
    best, prev = [1] * n, [-1] * n
    for i in range(n):
        for j in range(i):
            if items[j][1] <= items[i][1] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = int(np.argmax(best))
    keep = set()
    while i >= 0:
        keep.add(items[i][0])
        i = prev[i]
    return keep


TOK = W2VTok(VOCAB)


def place_doc(g, sess, hide_times):
    g = g.sort_values("order").reset_index(drop=True)
    ys_w = [TOK(t) for t in g["text"]]
    ys_f = [fa_tokens(t) for t in g["text"]]
    glob = [sess.find("w2v", y, sess.all_ranges(), 3) for y in ys_w]
    timed = [(not hide_times) and tm != "none" for tm in g["timing"]]
    # do the document times fit this audio? compare with confident global matches
    shift, times_note = 0.0, "ok"
    offs, agree = [], []
    for i, r in enumerate(g.itertuples()):
        if not timed[i] or not glob[i] or glob[i][0][3] > 0.2 or len(ys_w[i]) < 12:
            continue
        ref = r.t0 if r.timing == "interval" else r.tp
        off = glob[i][0][1] - ref
        offs.append(off)
        agree.append(-10.0 <= off <= (10.0 if r.timing == "interval" else 90.0))
    if len(offs) >= 3 and np.mean(agree) < 0.5:
        q1, med, q3 = np.percentile(offs, [25, 50, 75])
        if q3 - q1 < 5.0:  # constant shift: the document was timed on a copy that starts elsewhere
            shift, times_note = float(med), "shifted"
        else:  # the times belong to another recording: place by search and order
            timed = [False] * len(timed)
            times_note = "ignored"
    # timed examples first: window around the document time
    located = {}
    for i, r in enumerate(g.itertuples()):
        if not timed[i]:
            continue
        if r.timing == "interval":
            lo, hi = r.t0 + shift - 8.0, r.t1 + shift + 8.0
        else:
            lo, hi = r.tp + shift - 30.0, r.tp + shift + 90.0
        cands = sess.find("w2v", ys_w[i], [(p, lo, hi) for p in range(len(sess.dur))], 3)
        method = "window"
        if (not cands or cands[0][3] > 0.6) and glob[i] and glob[i][0][3] <= 0.15 and len(ys_w[i]) >= ANCHOR_L:
            cands, method = glob[i][:1], "global_override"
        located[i] = (cands, method)
    anchors = []
    for i, cands in enumerate(glob):
        if timed[i]:
            c = located[i][0]
            if c and c[0][3] <= ANCHOR_COST:
                anchors.append((i, (c[0][0], c[0][1])))
            continue
        if not cands:
            continue
        c1 = cands[0][3]
        margin = (cands[1][3] - c1) if len(cands) > 1 else 9.9
        if c1 <= ANCHOR_COST and len(ys_w[i]) >= ANCHOR_L and margin >= ANCHOR_MARGIN:
            anchors.append((i, (cands[0][0], cands[0][1])))
    keep = lis(anchors)
    pos = {i: k for i, k in anchors if i in keep}
    rows = []
    for i, r in enumerate(g.itertuples()):
        method, cands = None, []
        if timed[i]:
            cands, method = located[i]
        elif i in pos:
            cands, method = glob[i][:1], "anchor"
        else:
            prev = max((j for j in pos if j < i), default=None)
            nxt = min((j for j in pos if j > i), default=None)
            if prev is None and nxt is None:
                cands, method = glob[i][:1], "global"
            else:
                a = pos[prev] if prev is not None else None
                b = (pos[nxt][0], pos[nxt][1]) if nxt is not None else None
                cands = sess.find("w2v", ys_w[i], sess.between(a, b), 3)
                method = "between"
        rec = dict(
            eid=r.eid,
            method=method,
            doc_times=times_note,
            L=len(ys_w[i]),
            g_cost=glob[i][0][3] if glob[i] else np.nan,
            g_margin=(glob[i][1][3] - glob[i][0][3]) if len(glob[i]) > 1 else np.nan,
        )
        if cands:
            part, s, e, c = cands[0]
            f = sess.find("fa", ys_f[i], [(part, s - 1.5, e + 1.5)], 1)
            rec.update(
                rid=sess.rids[part],
                s=round(s, 2),
                e=round(e, 2),
                w2v_cost=round(c, 3),
                fa_cost=round(f[0][3], 3) if f else np.nan,
                fa_s=round(f[0][1], 2) if f else np.nan,
                fa_e=round(f[0][2], 2) if f else np.nan,
            )
        rows.append(rec)
    return rows


def main():
    ex_csv, em_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    hide = "--hide-times" in sys.argv
    only = {a for a in sys.argv[4:] if not a.startswith("--")}
    ex = pd.read_csv(ex_csv, keep_default_na=False, na_values=[""], dtype={"date": str})
    ex = ex[~ex["drop"] & ex["rids"].notna()].copy()
    have = {f[:-4] for f in os.listdir(em_dir) if f.endswith(".npz")}
    ex["rid_list"] = ex["rids"].str.split(";")
    ex = ex[
        ex["rid_list"].map(
            lambda l: all(x in have for x in l) and (not only or bool(set(l) & only))
        )
    ]
    done = (
        set(pd.read_csv(out_csv, usecols=["eid"])["eid"])
        if os.path.exists(out_csv)
        else set()
    )
    ex = ex[~ex["eid"].isin(done)]
    print("examples:", len(ex), "documents:", ex["src_file"].nunique(), flush=True)
    t0 = time.time()
    n = 0
    for (rids, doc), g in ex.groupby(["rids", "src_file"]):
        sess = Session(rids.split(";"), em_dir)
        rows = place_doc(g, sess, hide)
        pd.DataFrame(rows).to_csv(
            out_csv, mode="a", header=not os.path.exists(out_csv), index=False
        )
        n += len(g)
        print(f"{n}/{len(ex)} {doc} ({len(g)}) {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
