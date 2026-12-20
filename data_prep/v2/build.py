"""Assemble dataset v2 from located and refined examples.

Acceptance:
  all splits  MMS_FA QC passed (score >= 0.35, 3-25 chars/s, no speech inside long pauses), duration <= 20 s
  train       our model's match cost <= 0.45 per character
  dev/test    no model-based condition (generic QC only); no variants/parentheses in the transcription;
              not cut out of the middle of a longer stretch of speech
Duplicates (same audio found from several documents) and conflicts (different texts on the same audio)
are resolved per recording, best match first. Clips: [t0 - pad, t1 + pad], pad 0.25/0.3 s,
0.08 s on a side where speech continues.

Usage: python v2_build.py <examples.csv> <placed.csv> <refined.csv> <audio16k> <zip_listing.json> <out_dir>
                          --test KEP,... --dev BKV,...
"""

import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from prepare_even_asr_dataset import NOT_FOR_EVAL  # noqa: E402
from sessions import recordings  # noqa: E402

SR = 16000
# our model's match cost per character: strict when the model alone found the place,
# lenient when the document time confirms it; dev/test: only a sanity bound for searched examples
MAX_COST_SEARCH_TRAIN = 0.7
MAX_COST_TIMED_TRAIN = 1.5
MAX_COST_SEARCH_EVAL = 1.0
MAX_DUR = 20.0


def key_txt(t):
    return re.sub(r"[^\w]", "", str(t).lower())


def key_tr(t):
    return (
        re.sub(r"[^\w]", "", str(t).lower().replace("ё", "е"))
        if isinstance(t, str)
        else None
    )


def assign(cons, test, dev):
    c = set(cons.split(","))
    if c <= test:
        return "test"
    if c <= dev:
        return "dev"
    if not c & (test | dev):
        return "train"
    return "drop_mixed"


def main():
    ap = argparse.ArgumentParser()
    for a in ("examples", "placed", "refined", "audio", "listing", "out"):
        ap.add_argument(a)
    ap.add_argument("--test", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument(
        "--no-audio", action="store_true", help="only metadata and statistics"
    )
    args = ap.parse_args()
    test, dev = set(args.test.split(",")), set(args.dev.split(","))

    ex = pd.read_csv(
        args.examples, keep_default_na=False, na_values=[""], dtype={"date": str}
    )
    pl = pd.read_csv(args.placed)
    rf = pd.read_csv(args.refined)
    rf = rf.drop(columns=["win_start"], errors="ignore").rename(
        columns={"t0": "a0", "t1": "a1"}
    )
    df = ex.merge(pl, on="eid").merge(rf, on="eid")
    names = recordings(args.listing)
    rid2name = {f"r{i:04d}": n for i, n in enumerate(names)}
    df["recording"] = df["rid"].map(
        lambda r: os.path.splitext(os.path.basename(rid2name[r]))[0]
    )
    df["year"] = df["date"].str[:4].astype(int)
    df["located_by"] = np.where(df["method"].eq("window"), df["timing"], "search")
    df["split"] = df["consultants"].map(lambda c: assign(c, test, dev))
    df["flags"] = df["flags"].fillna("")
    df["embedded"] = (df["ctx_before"] > 0.4) & (df["ctx_after"] > 0.4)
    n0 = len(df)
    stats = {"located": n0}

    ok = df["status"].eq("ok")
    stats["qc_failed"] = int((~ok).sum())
    df = df[ok].copy()
    df["pad0"] = np.where(df["ctx_before"] > 0.3, 0.08, 0.25)
    df["pad1"] = np.where(df["ctx_after"] > 0.3, 0.08, 0.3)
    df["c0"] = (df["a0"] - df["pad0"]).clip(lower=0)
    df["c1"] = df["a1"] + df["pad1"]
    df["duration"] = (df["c1"] - df["c0"]).round(3)
    long_ = df["duration"] > MAX_DUR
    stats["too_long"] = int(long_.sum())
    df = df[~long_]
    gap_lim = np.where(df["split"].eq("train"), 3.0, 1.5)
    long_gap = df["max_gap"] > gap_lim
    stats["long_pause"] = int(long_gap.sum())
    df = df[~long_gap]
    tr = df["split"].eq("train")
    searched = df["located_by"].eq("search")
    lim = np.where(tr, np.where(searched, MAX_COST_SEARCH_TRAIN, MAX_COST_TIMED_TRAIN),
                   np.where(searched, MAX_COST_SEARCH_EVAL, np.inf))
    bad_cost = df["w2v_cost"] > lim
    stats["cost_rejected"] = int(bad_cost.sum())
    df = df[~bad_cost]
    ev = df["split"].isin(["dev", "test"])
    noeval = ev & (
        df["flags"].str.split(",").map(lambda f: bool(set(f) & NOT_FOR_EVAL))
        | df["embedded"]
    )
    stats["eval_variants_or_embedded"] = int(noeval.sum())
    df = df[~noeval]
    mixed = df["split"].eq("drop_mixed")
    stats["mixed_recordings"] = int(mixed.sum())
    df = df[~mixed].copy()

    # duplicates and conflicts, per recording, best first
    rank = {"interval": 0, "point": 1, "search": 2}
    df["_r"] = df["located_by"].map(rank)
    df["tkey"] = df["final_text"].map(key_txt)
    df = df.sort_values(["_r", "w2v_cost", "fa_score"], ascending=[True, True, False])
    keep, taken, dup, conflict = [], {}, 0, 0
    for i, r in df.iterrows():
        iv = taken.setdefault(r["rid"], [])
        hit = None
        for a, b, k in iv:
            ov = min(b, r["a1"]) - max(a, r["a0"])
            if ov > 0.5 * min(b - a, r["a1"] - r["a0"]):
                hit = k
                break
        if hit is None:
            iv.append((r["a0"], r["a1"], r["tkey"]))
            keep.append(i)
        elif hit == r["tkey"]:
            dup += 1
        else:
            conflict += 1
    stats["duplicates"], stats["conflicts"] = dup, conflict
    df = df.loc[keep].copy()

    # repeated stimuli in dev/test (as in v1)
    trn = df[df["split"] == "train"]
    tr_txt = set(trn["final_text"].map(key_txt))
    tr_tr = {k for k in trn["translation"].map(key_tr) if isinstance(k, str) and k}
    e = df["split"] != "train"
    df["seen_text"] = df["final_text"].map(key_txt).isin(tr_txt) & e
    df["seen_translation"] = (
        df["translation"].map(lambda t: (key_tr(t) or "") in tr_tr) & e
    )

    df = df.sort_values(["split", "recording", "a0"]).reset_index(drop=True)
    df["uid"] = [f"v2_{i:05d}" for i in range(len(df))]
    df["path"] = "clips/" + df["uid"] + ".wav"
    df["text"] = df["final_text"]
    df["text_changed"] = df["reading"].fillna(0).astype(int) > 0
    df["source"] = df["src_type"].map(
        {"session_docx": "word", "corpus_docx": "word_corpus", "eaf": "eaf"}
    )
    df["abs_start"] = df["c0"].round(3)
    df = df.rename(columns={"fa_score": "qc_score"})
    cols = [
        "uid",
        "path",
        "split",
        "text",
        "transcription",
        "translation",
        "gloss",
        "comment",
        "source",
        "src_file",
        "ex_id",
        "recording",
        "consultants",
        "speaker_hint",
        "date",
        "year",
        "duration",
        "abs_start",
        "located_by",
        "method",
        "w2v_cost",
        "qc_score",
        "cps",
        "max_gap",
        "ctx_before",
        "ctx_after",
        "flags",
        "text_changed",
        "seen_text",
        "seen_translation",
    ]
    os.makedirs(args.out, exist_ok=True)
    meta = df[cols]
    if not args.no_audio:
        clip_dir = os.path.join(args.out, "clips")
        shutil.rmtree(clip_dir, ignore_errors=True)
        os.makedirs(clip_dir)
        for rid, g in df.groupby("rid"):
            with sf.SoundFile(os.path.join(args.audio, rid + ".flac")) as f:
                for _, r in g.iterrows():
                    a, b = int(r["c0"] * SR), min(f.frames, int(r["c1"] * SR))
                    f.seek(a)
                    sf.write(
                        os.path.join(args.out, r["path"]),
                        f.read(b - a, dtype="float32"),
                        SR,
                        subtype="PCM_16",
                    )
    meta.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    for s in ("train", "dev", "test"):
        meta[meta["split"] == s].to_csv(os.path.join(args.out, f"{s}.csv"), index=False)
    json.dump(
        {"test": sorted(test), "dev": sorted(dev)},
        open(os.path.join(args.out, "split_speakers.json"), "w"),
        indent=1,
    )
    print("filters:", stats)
    summ = meta.groupby("split").agg(
        clips=("uid", "size"),
        minutes=("duration", lambda x: round(x.sum() / 60, 1)),
        recordings=("recording", "nunique"),
    )
    summ["consultants"] = [
        len(set(",".join(meta[meta.split == s]["consultants"]).split(",")))
        for s in summ.index
    ]
    print(summ)
    print(
        meta.groupby(["split", "located_by"])
        .agg(minutes=("duration", lambda x: round(x.sum() / 60, 1)))
        .unstack()
    )
    print("total hours:", round(meta["duration"].sum() / 3600, 2))


if __name__ == "__main__":
    main()
