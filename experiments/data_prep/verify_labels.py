"""Проверка пар «звук–текст» по исходным записям (шаг после prepare_even_asr_dataset.py).

Для train-клипов из группы риска (варианты «a / b», скобки, длинные паузы, расхождение с моделью-судьёй):
  1. находим клип в исходной записи (взаимная корреляция) и вырезаем окно ±4 с;
  2. выравниваем по окну все прочтения транскрипции (каждый вариант, оба подряд, повторы строк,
     необязательное в скобках с ним и без него) моделью MMS_FA, «*» по краям поглощает чужую речь;
     проверки как в основном скрипте: скор >= 0,35, 3–25 букв/с, пауза > 1,5 с без речи по Silero VAD;
  3. независимый судья, модель Т. Казаковой (w2v-BERT 2.0, Пакендорф), распознаёт старый и новый
     клип; CER в упрощённом алфавите показывает, какая пара «звук–текст» согласованнее.
Решение: перенарезать, если новая пара корректна и не хуже по судье; оставить, если судья подтверждает
старую; иначе исключить. dev/test не трогаются.

Запуск:
  python verify_labels.py --dataset even_asr_dataset --recordings <папка с zip-архивами записей> \
      --baseline-cer ../results/baseline/baseline_clip_cer_w2vbert.csv --out even_asr_dataset_clean
"""

import argparse
import io
import itertools
import json
import os
import re
import shutil
import sys
import zipfile
from fractions import Fraction

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import correlate, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_even_asr_dataset import CYR_RE, romanize, surface  # noqa: E402

SR = 16000
PAD = 4.0
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# те же cyr2lab / упрощённый алфавит, что в ноутбуке бейзлайнов
_nb = json.load(
    open(
        os.path.join(HERE, "..", "notebooks", "even_asr_baseline_eval.ipynb"),
        encoding="utf-8",
    )
)
_ns = {}
exec("".join(_nb["cells"][3]["source"]), _ns)
reduce_lab, cyr2lab, clean_cyr = _ns["reduce_lab"], _ns["cyr2lab"], _ns["clean_cyr"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def cer(ref, hyp):
    r, h = reduce_lab(ref), reduce_lab(hyp)
    return lev(r, h) / max(1, len(r))


def zip_name(zi):
    n = zi.filename
    if zi.flag_bits & 0x800:
        return n
    try:
        b = n.encode("cp437")
    except UnicodeEncodeError:
        return n
    for enc in ("utf-8", "cp866"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return n


def to16k(x, sr):
    if sr == SR:
        return x.astype(np.float32)
    f = Fraction(SR, sr).limit_denominator(1000)
    return resample_poly(x, f.numerator, f.denominator).astype(np.float32)


def read_seg(f, t0, t1):
    a = max(0, int(t0 * f.samplerate))
    b = min(f.frames, int(t1 * f.samplerate))
    f.seek(a)
    return to16k(
        f.read(b - a, dtype="float32", always_2d=True).mean(1), f.samplerate
    ), a / f.samplerate


def ncc_offset(x, y):
    if len(x) < len(y):
        return 0, 0.0
    c = correlate(x, y, mode="valid", method="fft")
    e = np.cumsum(np.concatenate([[0.0], x.astype(np.float64) ** 2]))
    n = c / np.sqrt(
        np.maximum(e[len(y) :] - e[: -len(y)], 1e-12)
        * float((y.astype(np.float64) ** 2).sum())
    )
    i = int(np.argmax(n))
    return i, float(n[i])


def candidates(raw, v1_text):
    """Все прочтения транскрипции; первое — текущий текст клипа."""
    out = [v1_text]
    t = str(raw).strip()
    if len(t) > 2 and t.startswith("*") and t.endswith("*"):
        t = t[1:-1]
    lines = [l.strip() for l in t.split("\n") if l.strip() and not CYR_RE.search(l)]
    phrases = []
    for l in lines:
        parts = [p.strip().lstrip("!") for p in re.split(r"\s+/\s+", l) if p.strip()]
        parts = [p for p in parts if p and not p.startswith("*")]
        if not parts:
            continue
        base = parts[0]
        bw = base.split()
        alts, tails = [base], []
        for p in parts[1:]:
            pw = p.split()
            if len(pw) < len(bw):  # «a b c / d»: d заменяет хвост фразы
                alts.append(" ".join(bw[: len(bw) - len(pw)] + pw))
                tails.append(p)
            else:
                alts.append(p)
        if tails:  # оба варианта подряд
            alts.append(base + " " + " ".join(tails))
        phrases.append(alts)
    raw_c = []
    for alts in phrases:
        for a in alts:
            opts = []
            for tok in a.split():
                if "/" in tok and not tok.startswith("("):
                    opts.append(
                        [x for x in tok.split("/") if x and not x.startswith("*")]
                        or [tok.split("/")[0]]
                    )
                else:
                    opts.append([tok])
            raw_c += [
                " ".join(c) for c in itertools.islice(itertools.product(*opts), 6)
            ]
    if len(phrases) > 1:  # повтор строк целиком
        raw_c.append(" ".join(p[0] for p in phrases))
    for c in list(raw_c):
        if "(" in c:  # необязательное в скобках: с ним
            raw_c.append(re.sub(r"[()]", "", re.sub(r"\(\*?/[^)]*\)", "", c)))
    for c in raw_c:
        s, _ = surface(c)
        if s and s not in out:
            out.append(s)
    return out[:16]


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def locate(meta, recordings, win_dir):
    index = {}
    for z in sorted(p for p in os.listdir(recordings) if p.endswith(".zip")):
        zf = zipfile.ZipFile(os.path.join(recordings, z))
        for zi in zf.infolist():
            n = zip_name(zi)
            if os.path.splitext(n)[1].lower() in (".mp3", ".wav", ".m4a", ".wma"):
                index.setdefault(
                    os.path.splitext(os.path.basename(n))[0].lower(), []
                ).append((z, zi))
    os.makedirs(win_dir, exist_ok=True)
    rows = []
    for rec, g in meta.groupby("recording"):
        if rec not in index:
            print("нет исходной записи:", rec)
            continue
        z, zi = sorted(
            index[rec],
            key=lambda c: (not c[1].filename.lower().endswith(".mp3"), c[1].file_size),
        )[0]
        with sf.SoundFile(
            io.BytesIO(zipfile.ZipFile(os.path.join(recordings, z)).read(zi))
        ) as f:
            for _, r in g.iterrows():
                y, _ = sf.read(r["abs_path"], dtype="float32")
                best = None
                for lo, hi in ((2.0, 35.0), (15.0, 90.0)):
                    x, x0 = read_seg(f, r["abs_start"] - lo, r["abs_start"] + hi)
                    off, sc = ncc_offset(x, y)
                    if best is None or sc > best[1]:
                        best = (x0 + off / SR, sc)
                    if sc > 0.6:
                        break
                c0 = best[0]
                c1 = c0 + len(y) / SR
                w, w0 = read_seg(f, c0 - PAD, c1 + PAD)
                sf.write(
                    os.path.join(win_dir, r["uid"] + ".wav"), w, SR, subtype="PCM_16"
                )
                rows.append(
                    dict(
                        uid=r["uid"],
                        win_start=round(w0, 3),
                        clip_start=round(c0, 3),
                        clip_end=round(c1, 3),
                        ncc=round(best[1], 3),
                    )
                )
    return pd.DataFrame(rows)


def realign(df, win_dir):
    import torchaudio
    from silero_vad import get_speech_timestamps, load_silero_vad

    b = torchaudio.pipelines.MMS_FA
    fa = b.get_model(with_star=True).to(DEV).eval()
    tok, aligner, vad = b.get_tokenizer(), b.get_aligner(), load_silero_vad()
    res = []
    for _, r in df.iterrows():
        w, _ = sf.read(os.path.join(win_dir, r["uid"] + ".wav"), dtype="float32")
        with torch.inference_mode():
            em = fa(torch.from_numpy(w).unsqueeze(0).to(DEV))[0][0].float().cpu()
        ratio = len(w) / em.shape[0] / SR
        speech = [
            (s["start"] / SR, s["end"] / SR)
            for s in get_speech_timestamps(torch.from_numpy(w), vad, sampling_rate=SR)
        ]
        cands = []
        for ci, text in enumerate(candidates(r["transcription"], r["text"])):
            try:
                spans = aligner(em, tok(["*"] + romanize(text).split() + ["*"]))[1:-1]
            except Exception:
                continue
            if not spans:
                continue
            times = [(sp[0].start * ratio, sp[-1].end * ratio) for sp in spans]
            score = float(np.mean([s.score for sp in spans for s in sp]))
            t0, t1 = times[0][0], times[-1][1]
            gaps = [(a[1], c[0]) for a, c in zip(times, times[1:]) if c[0] - a[1] > 1.5]
            gap_speech = sum(
                max(0.0, min(e, g1) - max(s, g0)) for g0, g1 in gaps for s, e in speech
            )
            cps = len(text.replace(" ", "")) / max(t1 - t0, 1e-3)
            cands.append(
                dict(
                    ci=ci,
                    text=text,
                    score=score,
                    t0=t0,
                    t1=t1,
                    gap_speech=gap_speech,
                    valid=score >= 0.35 and 3 <= cps <= 25 and gap_speech < 0.3,
                )
            )
        ok = [c for c in cands if c["valid"]]
        best = None
        if ok:
            top = max(c["score"] for c in ok)
            best = max(
                [c for c in ok if c["score"] >= top - 0.02],
                key=lambda c: (len(c["text"]), c["score"]),
            )
        res.append(
            dict(
                uid=r["uid"],
                v1_valid=any(c["ci"] == 0 and c["valid"] for c in cands),
                **({f"new_{k}": v for k, v in best.items()} if best else {}),
            )
        )
    del fa
    torch.cuda.empty_cache()
    return pd.DataFrame(res)


def judge(df, win_dir):
    from transformers import AutoModelForCTC, Wav2Vec2BertProcessor

    name = "tbkazakova/wav2vec-bert-2.0-even-pakendorf"
    proc = Wav2Vec2BertProcessor.from_pretrained(name)
    model = (
        AutoModelForCTC.from_pretrained(name, torch_dtype=torch.float16).to(DEV).eval()
    )

    @torch.inference_mode()
    def hyp(wav):
        f = proc(wav, sampling_rate=SR, return_tensors="pt")["input_features"].to(
            DEV, torch.float16
        )
        return cyr2lab(
            clean_cyr(
                proc.decode(model(input_features=f).logits.argmax(-1)[0].cpu().numpy())
            )
        )

    out = []
    for _, r in df.iterrows():
        rec = dict(
            uid=r["uid"],
            judge_old=cer(r["text"], hyp(sf.read(r["abs_path"], dtype="float32")[0])),
        )
        if isinstance(r.get("new_text"), str):
            w, _ = sf.read(os.path.join(win_dir, r["uid"] + ".wav"), dtype="float32")
            s = max(0.0, r["new_t0"] - 0.25)
            e = min(len(w) / SR, r["new_t1"] + 0.3)
            rec["judge_new"] = cer(r["new_text"], hyp(w[int(s * SR) : int(e * SR)]))
        out.append(rec)
    return pd.DataFrame(out)


def decide(r):
    if (
        isinstance(r.get("new_text"), str)
        and r["judge_new"] <= r["judge_old"] + 0.05
        and r["judge_new"] < 0.8
    ):
        return "recut"
    if (
        r["judge_old"] < 0.5
    ):  # судья подтверждает исходную пару (паузы с дыханием и запинками не в счёт)
        return "keep"
    return "drop"


def key_txt(t):
    return re.sub(r"[^\w]", "", str(t).lower())


def key_tr(t):
    return (
        re.sub(r"[^\w]", "", str(t).lower().replace("ё", "е"))
        if isinstance(t, str)
        else None
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        help="папка датасета после prepare_even_asr_dataset.py",
    )
    ap.add_argument(
        "--recordings", required=True, help="папка с zip-архивами исходных записей"
    )
    ap.add_argument(
        "--baseline-cer", required=True, help="CER судьи по клипам (results/baseline)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="verify_work")
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(args.dataset, "metadata.csv"))
    meta["abs_path"] = [os.path.join(args.dataset, p) for p in meta["path"]]
    judge_cer = pd.read_csv(args.baseline_cer)[["uid", "cer"]]
    tr = meta[meta["split"] == "train"].merge(judge_cer, on="uid", how="left")
    fl = tr["flags"].fillna("")
    risk = tr[
        fl.str.contains("variants|parens|pipe")
        | tr["qc_status"].eq("gap")
        | (tr["cer"] > 0.8)
    ]
    print("клипов на проверку:", len(risk))

    win_dir = os.path.join(args.work, "windows")
    df = risk.merge(locate(risk, args.recordings, win_dir), on="uid")
    df = df.merge(realign(df, win_dir), on="uid", how="left")
    df = df.merge(judge(df, win_dir), on="uid")
    df["decision"] = df.apply(decide, axis=1)
    os.makedirs(args.work, exist_ok=True)
    df.drop(columns=["abs_path"]).to_csv(
        os.path.join(args.work, "decisions.csv"), index=False
    )
    print(df["decision"].value_counts().to_dict())

    dec = df.set_index("uid")
    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(os.path.join(args.out, "clips"))
    rows = []
    for _, r in meta.iterrows():
        r = r.copy()
        d = dec.loc[r["uid"]] if r["uid"] in dec.index else None
        if d is not None and d["decision"] == "drop":
            continue
        if d is not None and d["decision"] == "recut":
            w, _ = sf.read(os.path.join(win_dir, r["uid"] + ".wav"), dtype="float32")
            s = max(0.0, d["new_t0"] - 0.25)
            e = min(len(w) / SR, d["new_t1"] + 0.3)
            sf.write(
                os.path.join(args.out, r["path"]),
                w[int(s * SR) : int(e * SR)],
                SR,
                subtype="PCM_16",
            )
            r["text"], r["duration"] = d["new_text"], round(e - s, 3)
            r["abs_start"], r["qc_score"], r["qc_status"] = (
                round(d["win_start"] + s, 3),
                round(d["new_score"], 3),
                "ok",
            )
        else:
            shutil.copy2(r["abs_path"], os.path.join(args.out, r["path"]))
        rows.append(r)
    out = pd.DataFrame(rows).drop(columns=["abs_path"])
    tr = out[out["split"] == "train"]
    tr_txt = set(tr["text"].map(key_txt))
    # NaN-переводы не считаются совпадением
    tr_tr = {k for k in tr["translation"].map(key_tr) if isinstance(k, str) and k}
    ev = out["split"] != "train"
    out["seen_text"] = out["text"].map(key_txt).isin(tr_txt) & ev
    out["seen_translation"] = (
        out["translation"].map(lambda t: (key_tr(t) or "") in tr_tr) & ev
    )
    out.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    for s in ("train", "dev", "test"):
        out[out["split"] == s].to_csv(os.path.join(args.out, f"{s}.csv"), index=False)
    shutil.copy2(
        os.path.join(args.dataset, "split_speakers.json"),
        os.path.join(args.out, "split_speakers.json"),
    )
    print(
        out.groupby("split").agg(
            clips=("uid", "size"),
            minutes=("duration", lambda x: round(x.sum() / 60, 1)),
        )
    )


if __name__ == "__main__":
    main()
