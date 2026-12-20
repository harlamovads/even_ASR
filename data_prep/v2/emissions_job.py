"""Even ASR v2: frame-level CTC log-posteriors for whole recordings (Kaggle T4 or local GPU).

For every recording writes em/<rid>.npz:
  w2v  uint8 [T, 42]  our fine-tuned w2v-BERT 2.0 (lab Latin), 40 ms frames
  fa   uint8 [T, 28]  MMS_FA (romanized, generic aligner), 20 ms frames, fp32 (fp16 overflows)
  n    number of 16 kHz samples
q = round(-log p * 10), clipped to 255 (0.1-nat steps, floor at -25.5).
Frame i of a model with step s covers roughly [i*s, i*s + window) samples.

The main process splits its shard between GPUs and starts one child process per GPU.
Nothing new is started after DEADLINE (the weekly Kaggle quota resets at 00:00 UTC).
"""

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

SHARD, NSHARDS, PRIOS = 0, 1, None  # patched per kernel
# optional stop time (ISO, UTC), e.g. EVE_DEADLINE=2026-12-18T23:10 before a weekly Kaggle quota reset
DEADLINE = (datetime.fromisoformat(os.environ["EVE_DEADLINE"]).replace(tzinfo=timezone.utc)
            if os.environ.get("EVE_DEADLINE") else datetime.max.replace(tzinfo=timezone.utc))
SR = 16000
STEP = 640  # 40 ms, a multiple of both models' frame steps
CORE = 750 * STEP  # 30 s written per window
CTX = 40 * STEP  # 1.6 s of context on each side
BATCH = int(os.environ.get("EVE_BATCH", "8"))
INP = os.environ.get("EVE_INPUT", "/kaggle/input")
OUT = os.environ.get("EVE_OUTPUT", "/kaggle/working")


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob(os.path.join(INP, "**", pattern), recursive=True))
    return hits[0] if hits else None


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True
    )
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode(ff, path):
    raw = subprocess.run(
        [
            ff,
            "-nostdin",
            "-v",
            "error",
            "-i",
            path,
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).copy()


def windows(n):
    out, cs = [], 0
    while cs < n:
        ce = min(cs + CORE, n)
        out.append((max(0, cs - CTX), min(n, ce + CTX), cs, ce))
        cs = ce
    return out


def put(em, q, a0, c0, c1):
    """Copy the core frames [c0, c1) of a window whose first frame is a0."""
    lo, hi = c0 - a0, min(c1 - a0, q.shape[0])
    if hi > lo:
        em[c0 : c0 + hi - lo] = q[lo:hi]


_FE = None


def _fe_init(path):
    global _FE
    from transformers import AutoFeatureExtractor

    _FE = AutoFeatureExtractor.from_pretrained(path)


def _fe_run(segs):
    f = _FE(segs, sampling_rate=SR, return_tensors="np")
    return f["input_features"].astype(np.float32), f["attention_mask"]


def worker(rank):
    import torch
    from transformers import AutoModelForCTC

    plan = json.load(open(os.path.join(OUT, "plan.json"), encoding="utf-8"))
    items, paths = plan["gpus"][rank], plan["paths"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = dev.type == "cuda"
    # our w2v-BERT: encoder in fp16, adapter + lm_head in fp32 (the adapter overflows in fp16)
    w2v = AutoModelForCTC.from_pretrained(paths["w2v"], dtype=torch.float32).to(dev).eval()
    if half:
        w2v.half()
        w2v.wav2vec2_bert.adapter.float()
        w2v.lm_head.float()

        def _to32(mod, args, kwargs):
            if args:
                args = (args[0].float(),) + tuple(args[1:])
            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = kwargs["hidden_states"].float()
            return args, kwargs

        w2v.wav2vec2_bert.adapter.register_forward_pre_hook(_to32, with_kwargs=True)
    # MMS_FA: conv front end in fp32 (overflows in fp16), transformer in fp16
    fa = torch.jit.load(paths["fa"], map_location=dev).eval()
    if half:
        fa.encoder.half()
    vw = w2v.config.vocab_size
    ff = ffmpeg_exe()
    import multiprocessing as mp

    pool = mp.get_context("spawn").Pool(int(os.environ.get("EVE_FE_PROCS", "2")), initializer=_fe_init, initargs=(paths["w2v"],))

    def quant(lp):
        return (-lp * 10).round_().clamp_(0, 255).to(torch.uint8).cpu()

    done_sec, t_start = 0.0, time.time()
    for k, it in enumerate(items):
        if datetime.now(timezone.utc) > DEADLINE:
            log(f"[gpu{rank}] deadline reached, stopping")
            break
        dst = os.path.join(OUT, "em", it["rid"] + ".npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        try:
            x = decode(ff, it["path"])
            n = len(x)
            ew = torch.full((-(-n // 640), vw), 255, dtype=torch.uint8)
            ef = torch.full((-(-n // 320), 28), 255, dtype=torch.uint8)
            batches = []
            groups = {}
            for w in windows(n):
                groups.setdefault(w[1] - w[0], []).append(w)
            for ws in groups.values():
                batches += [ws[i : i + BATCH] for i in range(0, len(ws), BATCH)]
            seg_lists = [[x[a:e] for a, e, _, _ in b] for b in batches]
            for b, segs, feats in zip(batches, seg_lists, pool.imap(_fe_run, seg_lists)):
                with torch.inference_mode():
                    lg = w2v(
                        input_features=torch.from_numpy(feats[0]).to(dev, torch.float16 if half else torch.float32),
                        attention_mask=torch.from_numpy(feats[1]).to(dev),
                    ).logits
                    q = quant(torch.log_softmax(lg.float(), -1))
                    for j, (a, _, cs, ce) in enumerate(b):
                        put(ew, q[j], a // 640, cs // 640, ce // 640)
                    xb = torch.from_numpy(np.stack(segs)).to(dev)
                    xb = torch.nn.functional.layer_norm(xb, (xb.shape[1],))
                    feats_fa, _ = fa.feature_extractor(xb, None)
                    h = fa.encoder(feats_fa.half() if half else feats_fa)
                    q2 = quant(torch.log_softmax(fa.aux(h.float()), -1))
                    for j, (a, _, cs, ce) in enumerate(b):
                        put(ef, q2[j], a // 320, cs // 320, ce // 320)
            tmp = dst[:-4] + ".tmp.npz"
            np.savez_compressed(tmp, w2v=ew.numpy(), fa=ef.numpy(), n=np.int64(n))
            os.replace(tmp, dst)
            done_sec += n / SR
            el = time.time() - t_start
            log(
                f"[gpu{rank}] {k + 1}/{len(items)} {it['rid']} {n / SR / 60:.1f} min in {time.time() - t0:.0f} s"
                f" | total {done_sec / 3600:.2f} h audio, {done_sec / max(el, 1):.0f}x realtime"
            )
        except Exception:  # noqa: BLE001
            log(f"[gpu{rank}] FAILED {it['rid']}\n{traceback.format_exc()[-1500:]}")


def main():
    os.makedirs(os.path.join(OUT, "em"), exist_ok=True)
    manifest = os.path.join(OUT, "recordings.csv")
    if not os.path.exists(manifest):
        manifest = find("recordings.csv")
    root = os.path.dirname(manifest)
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    items = []
    for r in rows:
        if r.get("use", "1") != "1" or float(r["seconds"]) <= 0:
            continue
        if PRIOS is not None and int(r.get("prio", 0)) not in PRIOS:
            continue
        p = find(r["rid"] + ".opus")
        if p:
            items.append(dict(rid=r["rid"], path=p, seconds=float(r["seconds"]), prio=int(r.get("prio", 0))))
    items.sort(key=lambda r: (r["prio"], -r["seconds"]))
    shards = [[] for _ in range(NSHARDS)]
    load = [0.0] * NSHARDS
    for it in items:
        i = load.index(min(load))
        shards[i].append(it)
        load[i] += it["seconds"]
    mine = shards[SHARD]
    import torch

    ngpu = max(1, torch.cuda.device_count())
    gpus, gl = [[] for _ in range(ngpu)], [0.0] * ngpu
    for it in mine:
        i = gl.index(min(gl))
        gpus[i].append(it)
        gl[i] += it["seconds"]
    w2v = os.environ.get("EVE_W2V") or os.path.dirname(
        find("model_w2vbert2_full/config.json")
    )
    fa = os.environ.get("EVE_FA") or find("mms_fa_fp32.ts.pt")
    plan = dict(gpus=gpus, paths=dict(w2v=w2v, fa=fa))
    json.dump(plan, open(os.path.join(OUT, "plan.json"), "w", encoding="utf-8"))
    log(
        f"shard {SHARD}/{NSHARDS}: {len(mine)} recordings, {sum(gl) / 3600:.1f} h, gpus {ngpu}, "
        f"torch {torch.__version__}, root {root}, w2v {w2v}, fa {fa}"
    )
    if os.environ.get("EVE_INLINE"):
        worker(0)
    else:
        procs = []
        for g in range(ngpu):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            procs.append(
                subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--worker", str(g)],
                    env=env,
                )
            )
        for p in procs:
            p.wait()
    done = glob.glob(os.path.join(OUT, "em", "*.npz"))
    log(f"finished: {len(done)} files in em/")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]))
    else:
        main()
