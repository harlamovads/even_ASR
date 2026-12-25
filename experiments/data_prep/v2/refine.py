"""Exact boundaries and QC for located examples (same criteria as v1).

For every located example: window [s - 1 s, e + 1 s] from the 16 kHz FLAC, MMS_FA forced alignment
(fp32, "*" on both edges) of every reading of the transcription (verify_labels.candidates),
Silero VAD for the pause rule. A reading is valid if score >= 0.35, 3 <= chars/s <= 25 and pauses
longer than 1.5 s between words contain < 0.3 s of speech. Among valid readings: the best score,
preferring the longer reading within 0.02 (verify_labels.realign rule).

Usage: python v2_refine.py <located.csv> <audio16k_dir> <out.csv>
"""

import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from prepare_even_asr_dataset import romanize  # noqa: E402
from verify_labels import candidates as readings  # noqa: E402

SR = 16000
MARGINS = (0.5, 2.0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    loc_csv, audio_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    import torchaudio
    from silero_vad import get_speech_timestamps, load_silero_vad

    df = pd.read_csv(loc_csv, keep_default_na=False, na_values=[""])
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv)["eid"])
    b = torchaudio.pipelines.MMS_FA
    fa = b.get_model(with_star=True).to(DEV).eval()
    tok, aligner, vad = b.get_tokenizer(), b.get_aligner(), load_silero_vad()
    rows, files = [], {}
    todo = df[~df["eid"].isin(done)].sort_values(["rid", "s"])
    print("to refine:", len(todo), flush=True)
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        path = os.path.join(audio_dir, r["rid"] + ".flac")
        if path not in files:
            files.clear()
            files[path] = sf.SoundFile(path)
        f = files[path]
        big = max(MARGINS)
        a = max(0, int((r["s"] - big) * SR))
        e = min(f.frames, int((r["e"] + big) * SR))
        f.seek(a)
        w_big = f.read(e - a, dtype="float32")
        a_s = a / SR
        rec = dict(eid=r["eid"], win_start=a_s)
        try:
            speech = [(a_s + x["start"] / SR, a_s + x["end"] / SR)
                      for x in get_speech_timestamps(torch.from_numpy(w_big), vad, sampling_rate=SR)]
            texts = readings(r["transcription"], r["text"])
            cands = []
            for mg in MARGINS:
                if any(c["valid"] and c["score"] >= 0.5 for c in cands):
                    break  # a clear pass in the first window: the wider one is not needed
                o = max(0.0, r["s"] - mg)
                i0 = int((o - a_s) * SR)
                i1 = min(len(w_big), int((r["e"] + mg - a_s) * SR))
                w = w_big[i0:i1]
                with torch.inference_mode():
                    em = fa(torch.from_numpy(w).unsqueeze(0).to(DEV))[0][0].float().cpu()
                ratio = len(w) / em.shape[0] / SR
                w0 = a_s + i0 / SR
                for ci, text in enumerate(texts):
                    try:
                        spans = aligner(em, tok(["*"] + romanize(text).split() + ["*"]))[1:-1]
                    except Exception:  # noqa: BLE001
                        continue
                    if not spans:
                        continue
                    times = [(w0 + sp[0].start * ratio, w0 + sp[-1].end * ratio) for sp in spans]
                    score = float(np.mean([x.score for sp in spans for x in sp]))
                    t0, t1 = times[0][0], times[-1][1]
                    gaps = [(x[1], y[0]) for x, y in zip(times, times[1:]) if y[0] - x[1] > 1.5]
                    gap_speech = sum(max(0.0, min(se, g1) - max(ss, g0)) for g0, g1 in gaps for ss, se in speech)
                    max_gap = max([y[0] - x[1] for x, y in zip(times, times[1:])], default=0.0)
                    cps = len(text.replace(" ", "")) / max(t1 - t0, 1e-3)
                    cands.append(dict(ci=ci, mg=mg, text=text, score=score, t0=t0, t1=t1, cps=cps, max_gap=max_gap,
                                      gap_speech=gap_speech,
                                      valid=score >= 0.35 and 3 <= cps <= 25 and gap_speech < 0.3))
            ok = [c for c in cands if c["valid"]]
            if ok:
                top = max(c["score"] for c in ok)
                best = max([c for c in ok if c["score"] >= top - 0.02], key=lambda c: (len(c["text"]), c["score"]))
                status = "ok"
            elif cands:
                best = max([c for c in cands if c["ci"] == 0] or cands, key=lambda c: c["score"])
                status = ("low_score" if best["score"] < 0.35 else
                          "bad_rate" if not 3 <= best["cps"] <= 25 else "gap")
            else:
                best, status = None, "no_alignment"
            if best:
                t0, t1 = best["t0"], best["t1"]
                rec.update(status=status, final_text=best["text"], reading=best["ci"], margin=best["mg"],
                           fa_score=round(best["score"], 3), cps=round(best["cps"], 1),
                           max_gap=round(best["max_gap"], 2), gap_speech=round(best["gap_speech"], 2),
                           t0=round(t0, 3), t1=round(t1, 3),
                           ctx_before=round(sum(max(0.0, min(se, t0) - max(ss, t0 - 0.5)) for ss, se in speech), 2),
                           ctx_after=round(sum(max(0.0, min(se, t1 + 0.5) - max(ss, t1)) for ss, se in speech), 2))
            else:
                rec.update(status=status)
        except Exception as ex:  # noqa: BLE001
            rec.update(status=f"error: {type(ex).__name__}: {str(ex)[:80]}")
        rows.append(rec)
        if k % 200 == 0 or k == len(todo):
            out = pd.DataFrame(rows)
            if os.path.exists(out_csv):
                out = pd.concat([pd.read_csv(out_csv), out])
            out.to_csv(out_csv, index=False)
            rows = []
            print(f"refined {k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
