"""CTC keyword search: where in a long recording is this transcription spoken?

cost[t, v] = max_u logp[t, u] - logp[t, v]  (>= 0; 0 where v is the model's own best guess)
For a label sequence y, kws() finds for every end frame the cheapest CTC path over a segment
ending there (free start), i.e. the segment that the model would read as y with the fewest
"corrections". The total cost of the best segment, divided by len(y), is the match cost.
"""

import json
import os

import numba
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FA_LABELS = (
    "-",
    "a",
    "i",
    "e",
    "n",
    "o",
    "u",
    "t",
    "s",
    "r",
    "m",
    "k",
    "l",
    "d",
    "g",
    "h",
    "y",
    "b",
    "p",
    "w",
    "c",
    "v",
    "j",
    "z",
    "f",
    "'",
    "q",
    "x",
)
FA_IDX = {c: i for i, c in enumerate(FA_LABELS)}
FA_BLANK = 0
ROMAN = {"ŋ": "ng", "ɲ": "n'", "ə": "e", "č": "ch", "š": "sh", "ž": "zh", "ǯ": "dzh"}
FA_STEP = 0.02
W2V_STEP = 0.04


class W2VTok:
    def __init__(self, vocab_json):
        self.vocab = json.load(open(vocab_json, encoding="utf-8"))
        self.blank = self.vocab["[PAD]"]
        self.sep = self.vocab["|"]

    def __call__(self, text):
        ids = []
        for c in text:
            if c == " ":
                if ids and ids[-1] != self.sep:
                    ids.append(self.sep)
            elif c in self.vocab:
                ids.append(self.vocab[c])
            elif c == "ɲ":  # модели, обученные на записи n' вместо ɲ
                ids += [self.vocab["n"], self.vocab["'"]]
        while ids and ids[-1] == self.sep:
            ids.pop()
        return np.array(ids, np.int32)


def fa_tokens(text):
    rom = "".join(ROMAN.get(c, c) for c in text)
    return np.array([FA_IDX[c] for c in rom if c in FA_IDX and c != "-"], np.int32)


def cost_matrix(q):
    lp = q.astype(np.float32) * -0.1
    return np.ascontiguousarray(lp.max(1, keepdims=True) - lp)


@numba.njit(cache=True)
def kws(cost, ys, blank):
    T = cost.shape[0]
    L = ys.shape[0]
    S = 2 * L + 1
    INF = 1e30
    a = np.full(S, INF, np.float32)
    st = np.zeros(S, np.int32)
    na = np.empty(S, np.float32)
    ns = np.empty(S, np.int32)
    best = np.full(T, INF, np.float32)
    beg = np.zeros(T, np.int32)
    for t in range(T):
        for s in range(S):
            lab = blank if s % 2 == 0 else ys[s // 2]
            m = a[s]
            ms = st[s]
            if s >= 1 and a[s - 1] < m:
                m = a[s - 1]
                ms = st[s - 1]
            if s >= 2 and s % 2 == 1 and ys[s // 2] != ys[s // 2 - 1] and a[s - 2] < m:
                m = a[s - 2]
                ms = st[s - 2]
            if (
                s == 1 and m > 0.0
            ):  # a segment may start at any frame with its first label
                m = 0.0
                ms = t
            na[s] = m + cost[t, lab]
            ns[s] = ms
        for s in range(S):
            a[s] = na[s]
            st[s] = ns[s]
        if a[S - 2] <= a[S - 1]:
            best[t] = a[S - 2]
            beg[t] = st[S - 2]
        else:
            best[t] = a[S - 1]
            beg[t] = st[S - 1]
    return best, beg


def candidates(best, beg, k=5, lo=0, hi=None):
    """Up to k non-overlapping cheapest segments [(start, end, cost)] (frames, end inclusive)."""
    hi = len(best) if hi is None else hi
    order = np.argsort(best[lo:hi]) + lo
    out = []
    for t in order:
        c = float(best[t])
        if c >= 1e29:
            break
        s = int(beg[t])
        if any(not (t < ps or s > pt) for ps, pt, _ in out):
            continue
        out.append((s, int(t), c))
        if len(out) >= k:
            break
    return out


def search(cost, ys, blank, k=5, lo=0, hi=None):
    """Search inside frames [lo, hi): returns candidates with absolute frames."""
    hi = cost.shape[0] if hi is None else min(hi, cost.shape[0])
    if len(ys) == 0 or hi - lo < len(ys):
        return []
    best, beg = kws(cost[lo:hi], ys, blank)
    return [(s + lo, e + lo, c) for s, e, c in candidates(best, beg, k)]
