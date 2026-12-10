"""Build a clean, speaker-split Even ASR dataset from the outputs of clean_even_clips.ipynb.

Inputs (unpacked from data-*.zip):
  word_model/aligned_best.csv + word_model/{ok,rejected}/*.wav   docx examples, already cut by MMS_FA
  eaf_plain/plain.csv + eaf_plain/*.wav                          eaf examples, cut by raw timestamps

Steps:
  1. Transcription -> surface form in the lab Latin notation (no morpheme marks, unified spelling).
     Variant selection mirrors normalize()/pick_variant() of clean_even_clips.ipynb, so the
     label matches the words the clip was cut for.
  2. Re-align every candidate clip with MMS_FA (inside the clip, "*" on the edges), trim it to the
     first/last word, reject low score / implausible speech rate / long pauses between words.
  3. MMS-LID-4017: p(eve), p(rus) per clip.
  4. Remove eaf/docx duplicates of the same utterance (overlapping time in the same recording).
  5. Speaker-disjoint split: a recording goes to a split only if all its consultants belong to it.

Run:  python prepare_even_asr_dataset.py --src <unpacked dir> --out <dataset dir>
"""
import argparse, json, os, re, shutil, unicodedata

import numpy as np
import pandas as pd
import soundfile as sf
import torch

SR = 16000

# ---------------------------------------------------------------------------
# 1. text
# ---------------------------------------------------------------------------
# spelling unification inside the lab notation (agreed rules can be edited here)
LAB_MAP = {
    "γ": "ɣ",   # Greek gamma instead of Latin gamma
    "ʂ": "š", "ʤ": "ǯ", "ø": "ɵ", "ө": "ɵ", "ӈ": "ŋ",
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
    "ɲ": "n'",  # n' is the dominant spelling (377 vs 110)
}
LAB_LETTERS = set("abcdefghijklmnopqrstuvwxyz") | set("əɨŋčšžǯɣɵɛɸ'")
# romanization for the MMS_FA aligner (its alphabet is a-z and ')
ROMAN = {"ŋ": "ng", "ɨ": "y", "ə": "e", "č": "ch", "š": "sh", "ž": "zh", "ǯ": "dzh",
         "ɣ": "g", "ɵ": "o", "ɛ": "e", "ɸ": "f"}

CYR_RE = re.compile(r"[А-Яа-яЁё]")
LINGUIST_RE = re.compile(r"я произнош|произнесла я|произнес(?:ла)? я|я произнесла|"
                         r"говорит не совсем так|продиктовал", re.I)


def pick_variant(t):
    """Same as in clean_even_clips.ipynb: first non-starred variant (line or ' / ' alternative)."""
    def _word_alt(m):
        opts = [o for o in m.group(0).split("/") if o and not o.startswith("*")]
        return opts[0] if opts else m.group(0).split("/")[0]
    t = re.sub(r"[^\s/]+(?:/[^\s/]+)+", _word_alt, t)
    variants = [v.strip() for v in re.split(r"\s*/\s*|\n", t) if v.strip()]
    good = [v for v in variants if not v.lstrip("!").startswith("*")]
    return good[0] if good else None


def surface(raw):
    """Linguistic transcription -> (surface text in lab Latin, flags)."""
    flags = []
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty"
    t = raw.strip()
    if len(t) > 2 and t.startswith("*") and t.endswith("*"):      # italics from docx
        t = t[1:-1]
    if re.search(r"\(\?|\?\?|\?(?=\w)", t): flags.append("uncertain")   # (?), ??, ?word; not a plain question mark
    if "нрзб" in t.lower() or "&&&" in t: flags.append("unintelligible")
    if "/" in t or "\n" in t: flags.append("variants")
    if "|" in t: flags.append("pipe")
    t = pick_variant(t.replace("|", " "))
    if t is None:
        return None, ",".join(flags + ["only_starred"])
    if re.search(r"\(.*?\)|\[.*?\]", t): flags.append("parens")
    if CYR_RE.search(t): flags.append("cyrillic")
    if re.search(r"\d", t): flags.append("digits")
    t = re.sub(r"\?\?.*?\?\?", " ", t)
    t = re.sub(r"(?<=\w)\([^()\s]*\)(?=[\w-])", "", t)   # tew-li(e)-d-di-n -> tew-li-d-di-n
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", t)
    t = unicodedata.normalize("NFC", t).replace("s̆", "š").lower()
    t = re.sub(r"[-=.]?[∅⊘]", "", t)                    # zero morpheme together with its hyphen
    t = re.sub(r"(?<=[\w'’])[-.=](?=[\w'’])", "", t)   # ur-ri-n -> urrin, entil'-ni -> entil'ni
    out = []
    for ch in t:
        ch = LAB_MAP.get(ch, ch)
        if all(c in LAB_LETTERS for c in ch):
            out.append(ch)
        elif unicodedata.category(ch) == "Mn":          # stray combining accents
            continue
        else:
            base = unicodedata.normalize("NFD", ch)[0]
            out.append(base if "a" <= base <= "z" else " ")
    t = re.sub(r"\s+", " ", "".join(out)).strip()
    t = re.sub(r"(^|\s)'+|'+(\s|$)", " ", t)            # apostrophes only inside words
    t = re.sub(r"\s+", " ", t).strip()
    if not re.search(r"[^\s']", t):
        return None, ",".join(flags + ["no_letters"])
    return t, ",".join(flags)


def romanize(t):
    return "".join(ROMAN.get(c, c) for c in t)


# ---------------------------------------------------------------------------
# speakers
# ---------------------------------------------------------------------------
ALIASES = {"INaE": "INE", "BM": "BML", "KNM": "KMN"}


def recording_info(path):
    """eve_BML,XKM_20220705_AB,TK,VP.WAV -> (recording key, consultants, date)."""
    b = os.path.basename(str(path))
    stem = os.path.splitext(b)[0]
    m = re.match(r"(?:eve|evn)_([^_]+)_(\d{8})", b, re.I)
    cons = tuple(sorted({ALIASES.get(c, c) for c in m.group(1).split(",")}))
    return stem.lower(), cons, m.group(2)


# ---------------------------------------------------------------------------
# 2-3. alignment QC and LID
# ---------------------------------------------------------------------------
class Aligner:
    def __init__(self, device):
        import torchaudio
        b = torchaudio.pipelines.MMS_FA
        self.device = device
        self.model = b.get_model(with_star=True).to(device).eval()
        self.tokenizer = b.get_tokenizer()
        self.aligner = b.get_aligner()

    @torch.inference_mode()
    def align(self, wav, text):
        words = ["*"] + romanize(text).split() + ["*"]
        x = torch.from_numpy(wav).float().unsqueeze(0).to(self.device)
        emission, _ = self.model(x)
        spans = self.aligner(emission[0], self.tokenizer(words))
        ratio = x.shape[1] / emission.shape[1] / SR
        real = spans[1:-1]
        times = [(sp[0].start * ratio, sp[-1].end * ratio) for sp in real]
        score = float(np.mean([s.score for sp in real for s in sp]))
        gaps = [b[0] - a[1] for a, b in zip(times, times[1:])]
        return times[0][0], times[-1][1], score, max(gaps, default=0.0)


class LID:
    def __init__(self, device):
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        name = "facebook/mms-lid-4017"
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(name).to(device).half().eval()
        self.device = device
        l2i = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.eve, self.rus = l2i["eve"], l2i["rus"]

    @torch.inference_mode()
    def __call__(self, wav):
        inp = self.fe(wav, sampling_rate=SR, return_tensors="pt")
        logits = self.model(inp["input_values"].to(self.device).half()).logits[0].float()
        p = logits.softmax(-1)
        return round(p[self.eve].item(), 4), round(p[self.rus].item(), 4), \
            self.model.config.id2label[int(p.argmax())]


def load_wav(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    assert sr == SR, (path, sr)
    return wav


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------
def candidates(src):
    rows = []
    w = pd.read_csv(os.path.join(src, "word_model/aligned_best.csv"))
    # status_v2 of the original notebook: score >= 0.35 and 3 <= cps <= 25
    w = w[w["text_norm"].notna() & (w["score"] >= 0.35) & w["cps"].between(3, 25)]
    for _, r in w.iterrows():
        sub = "ok" if r["status"] == "ok" else "rejected"
        rows.append(dict(source="word", audio=os.path.join(src, "word_model", sub, os.path.basename(r["out_path"])),
                         src_orig=r["src_orig"], transcription=r["transcription"],
                         translation=r["translation"], gloss=r["gloss"], comment=r["comment"],
                         abs_start=r["new_start_ms"] / 1000))
    e = pd.read_csv(os.path.join(src, "eaf_plain/plain.csv"))
    e = e[e["text_norm"].notna()]
    for _, r in e.iterrows():
        rows.append(dict(source="eaf", audio=os.path.join(src, "eaf_plain", os.path.basename(r["out_path"])),
                         src_orig=r["src_orig"], transcription=r["transcription"],
                         translation=r["translation"], gloss=r["gloss"], comment=r["comment"],
                         abs_start=r["start"] / 1000))
    df = pd.DataFrame(rows)
    df = df[df["audio"].map(os.path.exists)].reset_index(drop=True)
    norm = df["transcription"].map(surface)
    df["text"] = norm.map(lambda x: x[0])
    df["flags"] = norm.map(lambda x: x[1])
    lingv = df["comment"].fillna("").str.contains(LINGUIST_RE)
    df.loc[lingv, "flags"] = df.loc[lingv, "flags"].map(lambda f: ",".join(x for x in [f, "linguist_voice"] if x))
    info = df["src_orig"].map(recording_info)
    df["recording"] = info.map(lambda x: x[0])
    df["consultants"] = info.map(lambda x: ",".join(x[1]))
    df["date"] = info.map(lambda x: x[2])
    df["year"] = df["date"].str[:4].astype(int)
    return df


# never used
DROP_ALWAYS = {"uncertain", "unintelligible", "only_starred", "cyrillic", "digits",
               "linguist_voice", "no_letters", "empty"}
# kept for training (re-alignment checks them), but not used for dev/test
NOT_FOR_EVAL = {"variants", "parens", "pipe"}


def qc(df, device, min_score=0.35, cps_range=(3.0, 25.0), max_gap=1.5, pad=(0.25, 0.3)):
    al = Aligner(device)
    out = []
    for i, r in df.iterrows():
        rec = {}
        try:
            wav = load_wav(r["audio"])
            t0, t1, score, gap = al.align(wav, r["text"])
            s = max(0.0, t0 - pad[0]); e = min(len(wav) / SR, t1 + pad[1])
            speech = max(t1 - t0, 1e-3)
            cps = len(r["text"].replace(" ", "")) / speech
            status = ("low_score" if score < min_score else
                      "bad_rate" if not (cps_range[0] <= cps <= cps_range[1]) else
                      "gap" if gap > max_gap else "ok")
            rec = dict(qc_status=status, qc_score=round(score, 3), cps=round(cps, 1), max_gap=round(gap, 2),
                       trim_start=round(s, 3), trim_end=round(e, 3), duration=round(e - s, 3),
                       orig_duration=round(len(wav) / SR, 3))
        except Exception as ex:
            rec = dict(qc_status=f"error: {type(ex).__name__}: {str(ex)[:80]}")
        out.append(rec)
        if (len(out)) % 500 == 0:
            print("  aligned", len(out), "/", len(df), flush=True)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def dedupe(df):
    """eaf and docx often hold the same utterance: same recording, overlapping time. Keep the best."""
    df = df.copy()
    df["t0"] = df["abs_start"] + df["trim_start"]
    df["t1"] = df["t0"] + df["duration"]
    df = df.assign(_ok=df["qc_status"].eq("ok")).sort_values(["_ok", "qc_score"], ascending=False).drop(columns="_ok")
    keep, taken = [], {}
    for i, r in df.iterrows():
        iv = taken.setdefault(r["recording"], [])
        dup = False
        for a, b in iv:
            ov = min(b, r["t1"]) - max(a, r["t0"])
            if ov > 0.5 * min(b - a, r["t1"] - r["t0"]):
                dup = True; break
        if not dup:
            iv.append((r["t0"], r["t1"])); keep.append(i)
    print(f"dedupe: {len(df)} -> {len(keep)}")
    return df.loc[keep].drop(columns=["t0", "t1"])


def assign_split(df, test_spk, dev_spk):
    def f(cons):
        c = set(cons.split(","))
        if c <= test_spk: return "test"
        if c <= dev_spk: return "dev"
        if not c & (test_spk | dev_spk): return "train"
        return "drop_mixed"
    return df["consultants"].map(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/zlovoblachko/even_language/extracted")
    ap.add_argument("--out", default="/home/zlovoblachko/even_language/even_asr_dataset")
    ap.add_argument("--cache", default=None, help="csv with QC results to reuse")
    ap.add_argument("--test", default="KEP,TJE,SAN,CNG,LMP,BTE,PJI,INE")
    ap.add_argument("--dev", default="BKV,XNN,CVS,SKE,APA,KMN,TMN")
    ap.add_argument("--train_max_gap", type=float, default=3.0,
                    help="clips with a pause between words up to this long are kept for train only")
    ap.add_argument("--max_dur", type=float, default=20.0)
    ap.add_argument("--no_lid", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    cache = args.cache or os.path.join(args.out, "_qc_cache.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache, keep_default_na=False, na_values=[""])
        print("QC cache:", cache, len(df))
    else:
        df = candidates(args.src)
        print("candidates:", len(df), df["source"].value_counts().to_dict())
        fl = df["flags"].fillna("").str.split(",")
        bad = fl.map(lambda f: bool(set(f) & DROP_ALWAYS)) | df["text"].isna()
        print("dropped by text flags:", int(bad.sum()))
        df = df[~bad].reset_index(drop=True)
        df = qc(df, device)
        df.to_csv(cache, index=False)
    if not args.no_lid and "p_eve" not in df.columns:
        lid = LID(device)
        ok = df["qc_status"] == "ok"
        res = []
        for _, r in df[ok].iterrows():
            w = load_wav(r["audio"])[int(r["trim_start"] * SR):int(r["trim_end"] * SR)]
            res.append(lid(w))
        df.loc[ok, "p_eve"] = [x[0] for x in res]
        df.loc[ok, "p_rus"] = [x[1] for x in res]
        df.loc[ok, "lid_top"] = [x[2] for x in res]
        df.to_csv(cache, index=False)

    print("QC status:", df["qc_status"].value_counts().to_dict())
    keep = (df["qc_status"] == "ok") | ((df["qc_status"] == "gap") & (df["max_gap"] <= args.train_max_gap))
    df = df[keep & (df["duration"] <= args.max_dur)]
    df = dedupe(df)

    test_spk, dev_spk = set(args.test.split(",")), set(args.dev.split(","))
    df["split"] = assign_split(df, test_spk, dev_spk)
    print("mixed recordings dropped:", (df["split"] == "drop_mixed").sum())
    df = df[df["split"] != "drop_mixed"].copy()
    noeval = df["flags"].fillna("").str.split(",").map(lambda f: bool(set(f) & NOT_FOR_EVAL)) | (df["qc_status"] != "ok")
    print("dev/test examples with variants/parens/gap removed:", int((noeval & (df["split"] != "train")).sum()))
    df = df[~(noeval & (df["split"] != "train"))].copy()

    # repeated stimuli: does a test/dev example also occur (by text or translation) in train?
    def key_txt(t): return re.sub(r"[^\w]", "", str(t).lower())
    def key_tr(t): return re.sub(r"[^\w]", "", str(t).lower().replace("ё", "е")) if isinstance(t, str) else None
    tr = df[df["split"] == "train"]
    tr_txt = set(tr["text"].map(key_txt))
    tr_tr = {k for k in tr["translation"].map(key_tr) if isinstance(k, str) and k}   # NaN-переводы не считаются совпадением
    df["seen_text"] = df["text"].map(key_txt).isin(tr_txt) & (df["split"] != "train")
    df["seen_translation"] = df["translation"].map(lambda t: (key_tr(t) or "") in tr_tr) & (df["split"] != "train")

    # write clips
    clip_dir = os.path.join(args.out, "clips")
    shutil.rmtree(clip_dir, ignore_errors=True); os.makedirs(clip_dir)
    df = df.sort_values(["split", "recording", "abs_start"]).reset_index(drop=True)
    df["uid"] = [f"eve_{i:05d}" for i in range(len(df))]
    for _, r in df.iterrows():
        w = load_wav(r["audio"])[int(r["trim_start"] * SR):int(r["trim_end"] * SR)]
        sf.write(os.path.join(clip_dir, r["uid"] + ".wav"), w, SR, subtype="PCM_16")
    df["path"] = "clips/" + df["uid"] + ".wav"
    cols = ["uid", "path", "split", "text", "transcription", "translation", "gloss", "comment",
            "source", "recording", "consultants", "date", "year", "duration", "abs_start",
            "qc_status", "qc_score", "cps", "max_gap", "p_eve", "p_rus", "lid_top", "flags",
            "seen_text", "seen_translation"]
    df[[c for c in cols if c in df.columns]].to_csv(os.path.join(args.out, "metadata.csv"), index=False)

    summ = df.groupby("split").agg(clips=("uid", "size"), hours=("duration", lambda x: round(x.sum() / 3600, 3)),
                                   recordings=("recording", "nunique"))
    print(summ)
    vocab = sorted(set("".join(df.loc[df["split"] == "train", "text"])))
    print("train alphabet:", "".join(vocab))
    with open(os.path.join(args.out, "split_speakers.json"), "w") as f:
        json.dump({"test": sorted(test_spk), "dev": sorted(dev_spk)}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
