"""Decode every raw recording once: 16 kHz mono FLAC (local work) + 16 kHz mono Opus (Kaggle upload).

Usage: python v2_transcode.py <data_dir_with_zips> <out_dir> [workers]
Writes <out_dir>/recordings.csv (rid, stem, ext, zip, member, seconds).
"""

import concurrent.futures as cf
import csv
import io
import os
import shutil
import subprocess
import sys
import zipfile

import imageio_ffmpeg
import soundfile as sf

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
AUDIO = (".mp3", ".wav", ".m4a", ".wma", ".flac")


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


def listing(data_dir):
    items = []
    for z in sorted(f for f in os.listdir(data_dir) if f.endswith(".zip")):
        zf = zipfile.ZipFile(os.path.join(data_dir, z))
        for zi in zf.infolist():
            n = zip_name(zi)
            ext = os.path.splitext(n)[1].lower()
            if ext in AUDIO:
                items.append(dict(zip=z, member=zi.filename, name=n, inner=""))
            elif n.lower().endswith(
                ".wav.zip"
            ):  # one recording sits in a nested archive
                inner = zipfile.ZipFile(io.BytesIO(zf.read(zi)))
                for zj in inner.infolist():
                    m = zip_name(zj)
                    if os.path.splitext(m)[1].lower() in AUDIO:
                        items.append(
                            dict(zip=z, member=zi.filename, name=m, inner=zj.filename)
                        )
    items.sort(key=lambda r: r["name"])
    for i, r in enumerate(items):
        r["rid"] = f"r{i:04d}"
        r["stem"] = os.path.splitext(os.path.basename(r["name"]))[0]
        r["ext"] = os.path.splitext(r["name"])[1].lower()
    return items


def work(r, data_dir, out_dir, tmp_dir):
    flac = os.path.join(out_dir, "audio16k", r["rid"] + ".flac")
    opus = os.path.join(out_dir, "opus16k", r["rid"] + ".opus")
    if os.path.exists(flac) and os.path.exists(opus):
        return r["rid"], sf.info(flac).frames / 16000, "cached"
    tmp = os.path.join(tmp_dir, r["rid"] + r["ext"])
    zf = zipfile.ZipFile(os.path.join(data_dir, r["zip"]))
    with zf.open(r["member"]) as src:
        if r["inner"]:
            src = zipfile.ZipFile(io.BytesIO(src.read())).open(r["inner"])
        with open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
    cmd = [
        FFMPEG,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        tmp,
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        flac + ".part.flac",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libopus",
        "-b:a",
        "24k",
        "-application",
        "voip",
        opus + ".part.opus",
    ]
    p = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    os.remove(tmp)
    if p.returncode != 0:
        return r["rid"], -1.0, p.stderr[-300:]
    os.replace(flac + ".part.flac", flac)
    os.replace(opus + ".part.opus", opus)
    return r["rid"], sf.info(flac).frames / 16000, p.stderr[-200:].strip()


def main():
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    tmp_dir = os.path.join(out_dir, "_tmp")
    for d in ("audio16k", "opus16k", "_tmp"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    items = listing(data_dir)
    print("recordings:", len(items), flush=True)
    dur = {}
    with cf.ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(work, r, data_dir, out_dir, tmp_dir): r for r in items}
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = futs[f]
            try:
                rid, sec, msg = f.result()
            except Exception as e:  # noqa: BLE001
                rid, sec, msg = r["rid"], -1.0, f"{type(e).__name__}: {e}"
            dur[rid] = sec
            print(
                f"{k}/{len(items)} {rid} {r['name']} {sec / 3600:.2f} h {msg[:200]}",
                flush=True,
            )
    with open(
        os.path.join(out_dir, "recordings.csv"), "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(
            fh, ["rid", "stem", "ext", "zip", "member", "inner", "name", "seconds"]
        )
        w.writeheader()
        for r in items:
            w.writerow(
                {
                    k: r[k]
                    for k in ("rid", "stem", "ext", "zip", "member", "inner", "name")
                }
                | {"seconds": round(dur.get(r["rid"], -1), 3)}
            )
    ok = [s for s in dur.values() if s > 0]
    print(f"done: {len(ok)}/{len(items)} ok, {sum(ok) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
