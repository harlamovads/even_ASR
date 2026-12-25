"""Таблицы для ноутбука notebooks/even_speech_detection.ipynb из того, что получилось при сборке датасета v2.

    python prepare_tables.py <папка work/v2> <папка датасета с metadata.csv> <куда сложить>

clips.csv       клипы датасета: запись, начало и конец звучания (первая и последняя буква), границы самого клипа
marked.csv      все места, которые лаборатория когда-либо размечала, в том числе не вошедшие в датасет
recordings.csv  записи, из которых взяты клипы, с длиной и частью (train, dev, test)
"""

import os
import sys

import numpy as np
import pandas as pd


def main(work, dataset, out):
    os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(os.path.join(dataset, "metadata.csv"))
    recordings = pd.read_csv(os.path.join(work, "recordings.csv"))
    examples = pd.read_csv(os.path.join(work, "examples.csv"), low_memory=False)
    placed = pd.read_csv(os.path.join(work, "placed.csv"))[["eid", "rid"]]
    refined = pd.read_csv(os.path.join(work, "refined.csv"))[["eid", "t0", "t1", "ctx_before"]]

    # место каждого примера в записи; клип начинается чуть раньше первой буквы (отступ тот же, что в build.py)
    places = examples[["eid", "ex_id", "src_file"]].merge(placed, on="eid").merge(refined, on="eid")
    places["cut_from"] = (places["t0"] - np.where(places["ctx_before"] > 0.3, 0.08, 0.25)).clip(lower=0)

    clips = meta[["uid", "split", "src_file", "ex_id", "consultants", "located_by", "text", "abs_start", "duration"]]
    clips = clips.merge(places, on=["src_file", "ex_id"])
    clips["shift"] = (clips["cut_from"] - clips["abs_start"]).abs()
    clips = clips.sort_values("shift").drop_duplicates("uid").sort_values("uid")
    assert len(clips) == len(meta) and clips["shift"].max() < 0.01, "клипы не сошлись с таблицей мест"
    clips["cut_from"] = clips["abs_start"]
    clips["cut_to"] = (clips["abs_start"] + clips["duration"]).round(3)
    clips = clips.rename(columns={"t0": "start", "t1": "end"})
    columns = ["uid", "split", "rid", "start", "end", "cut_from", "cut_to", "consultants", "located_by", "text"]
    clips[columns].to_csv(os.path.join(out, "clips.csv"), index=False)

    timed = examples[examples["t0"].notna() & examples["rids"].notna()].copy()
    timed["rid"] = timed["rids"].str.split(",")
    timed = timed.explode("rid")
    marked = pd.concat([places[["rid", "t0", "t1"]], timed[["rid", "t0", "t1"]]])
    marked.columns = ["rid", "start", "end"]
    marked["rid"] = marked["rid"].str.strip()
    marked = marked[marked["end"] > marked["start"]].sort_values(["rid", "start"])
    marked.to_csv(os.path.join(out, "marked.csv"), index=False)

    used = clips.groupby("rid").agg(split=("split", "first"), consultants=("consultants", "first"), clips=("uid", "size"))
    used = used.reset_index().merge(recordings[["rid", "stem", "seconds"]], on="rid").sort_values(["split", "rid"])
    used.to_csv(os.path.join(out, "recordings.csv"), index=False)
    print(f"клипов {len(clips)}, размеченных мест {len(marked)}, записей {len(used)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
