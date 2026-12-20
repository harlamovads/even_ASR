"""Create Kaggle kernel folders for the emissions job (one per shard).

Usage: python v2_make_kernels.py <out_dir> <nshards> <dataset_slug> [<dataset_slug> ...]
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

LAUNCHER = """# Even ASR v2: frame-level CTC posteriors for whole recordings (launcher).
# The real job is written to a file and run as a normal Python process, so that it can start
# one worker process per GPU regardless of how Kaggle executes this file.
import subprocess, sys
SRC = {src!r}
MANIFEST = {manifest!r}
open("/kaggle/working/eve_job.py", "w", encoding="utf-8").write(SRC)
open("/kaggle/working/recordings.csv", "w", encoding="utf-8").write(MANIFEST)
p = subprocess.Popen([sys.executable, "-u", "/kaggle/working/eve_job.py"], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
print("exit code", p.wait(), flush=True)
"""


def main():
    out, nshards, prios, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    manifest = open(sys.argv[5], encoding="utf-8").read()
    datasets = sys.argv[6:]
    prios = tuple(int(x) for x in prios.split(","))
    src = open(os.path.join(HERE, "emissions_job.py"), encoding="utf-8").read()
    for k in range(nshards):
        s = src.replace(
            "SHARD, NSHARDS, PRIOS = 0, 1, None  # patched per kernel",
            f"SHARD, NSHARDS, PRIOS = {k}, {nshards}, {prios!r}",
        )
        assert s != src
        d = os.path.join(out, f"kaggle_{tag}{k}")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "job.py"), "w", encoding="utf-8").write(
            LAUNCHER.format(src=s, manifest=manifest)
        )
        meta = {
            "id": f"futynmaker/even-asr-v2-em-{tag}{k}",
            "title": f"even-asr-v2-em-{tag}{k}",
            "code_file": "job.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": datasets,
            "competition_sources": [],
            "kernel_sources": ["futynmaker/even-asr-ft-w2vbert2-full"],
            "model_sources": [],
        }
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print("wrote", d)


if __name__ == "__main__":
    main()
