"""Hidden-time validation of v2_place on examples that do have interval timestamps.

correct  = the chosen span overlaps the document interval (+-1.5 s)
repeat   = elsewhere, but our model reads the text both there and at the document interval (cost <= 0.2):
           a repetition, the clip is still right
Usage: python v2_eval_place.py <examples.csv> <placed_hidden.csv> <em_dir>
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from search import W2V_STEP, W2VTok, cost_matrix, search  # noqa: E402

TOK = W2VTok(
    (os.environ.get("EVE_VOCAB") or __import__("huggingface_hub").hf_hub_download("Futyn-Maker/even-asr-w2v-bert-2.0", "vocab.json"))
)
V1_TEST = {"KEP", "TJE", "SAN", "CNG", "LMP", "BTE", "PJI", "INE"}


def main():
    ex = pd.read_csv(
        sys.argv[1], keep_default_na=False, na_values=[""], dtype={"date": str}
    )
    p = pd.read_csv(sys.argv[2])
    em_dir = sys.argv[3]
    m = p.merge(
        ex[["eid", "text", "t0", "t1", "consultants", "src_type", "rids"]], on="eid"
    )
    m = m[m["t0"].notna() & m["s"].notna()].copy()
    m["correct"] = (m["s"] < m["t1"] + 1.5) & (m["e"] > m["t0"] - 1.5)
    cost_doc = []
    cache = {}
    for _, r in m.iterrows():
        if r["correct"]:
            cost_doc.append(np.nan)
            continue
        if r["rid"] not in cache:
            cache.clear()
            cache[r["rid"]] = cost_matrix(
                np.load(os.path.join(em_dir, r["rid"] + ".npz"))["w2v"]
            )
        ys = TOK(r["text"])
        c = search(
            cache[r["rid"]],
            ys,
            TOK.blank,
            k=1,
            lo=int((r["t0"] - 2) / W2V_STEP),
            hi=int((r["t1"] + 2) / W2V_STEP) + 1,
        )
        cost_doc.append(c[0][2] / max(1, len(ys)) if c else 9.0)
    m["cost_doc"] = cost_doc
    m["repeat"] = ~m["correct"] & (m["w2v_cost"] <= 0.2) & (m["cost_doc"] <= 0.2)
    m["ok"] = m["correct"] | m["repeat"]
    m["group"] = np.where(
        m["consultants"].map(lambda c: set(c.split(",")) <= V1_TEST),
        "test_speakers",
        "train_speakers",
    )
    m["Lbin"] = pd.cut(m["L"], [0, 7, 12, 20, 200])
    m["cbin"] = pd.cut(m["w2v_cost"], [-1, 0.2, 0.45, 0.7, 1.0, 99])
    print("examples:", len(m))
    for col in ("group", "method", "Lbin", "cbin"):
        print(
            m.groupby(["group", col] if col != "group" else col, observed=True)
            .agg(n=("eid", "size"), correct=("correct", "mean"), ok=("ok", "mean"))
            .round(3)
            .to_string(),
            "\n",
        )
    for g in ("train_speakers", "test_speakers"):
        s = m[m["group"] == g]
        for th in (0.45, 0.7, 1.0):
            a = s[s["w2v_cost"] <= th]
            print(
                f"{g} cost<={th}: kept {len(a)}/{len(s)} ({len(a) / max(1, len(s)):.2f}) ok {a['ok'].mean():.3f}"
            )
    m.to_csv(sys.argv[2].replace(".csv", "_eval.csv"), index=False)


if __name__ == "__main__":
    main()
