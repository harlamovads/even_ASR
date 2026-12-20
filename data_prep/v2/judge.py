"""Independent label check for reporting (not used for selection): T. Kazakova's w2v-BERT 2.0 model
transcribes the clips; CER in the reduced alphabet, compared between clips located by document
intervals and by search.

Usage: python v2_judge.py <dataset_dir> <out.csv> [splits]
"""

import os
import sys

import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from verify_labels import cer, clean_cyr, cyr2lab  # noqa: E402

SR = 16000


def main():
    ds, out = sys.argv[1], sys.argv[2]
    splits = sys.argv[3].split(",") if len(sys.argv) > 3 else ["dev", "test"]
    from transformers import AutoModelForCTC, Wav2Vec2BertProcessor

    name = "tbkazakova/wav2vec-bert-2.0-even-pakendorf"
    proc = Wav2Vec2BertProcessor.from_pretrained(name)
    model = AutoModelForCTC.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
    m = pd.read_csv(os.path.join(ds, "metadata.csv"))
    m = m[m["split"].isin(splits)]
    rows = []
    for k, (_, r) in enumerate(m.iterrows(), 1):
        w, _ = sf.read(os.path.join(ds, r["path"]), dtype="float32")
        f = proc(w, sampling_rate=SR, return_tensors="pt")["input_features"].to(
            "cuda", torch.float16
        )
        with torch.inference_mode():
            hyp = cyr2lab(
                clean_cyr(
                    proc.decode(
                        model(input_features=f).logits.argmax(-1)[0].cpu().numpy()
                    )
                )
            )
        rows.append(
            dict(uid=r["uid"], kaz_hyp=hyp, kaz_cer=round(cer(r["text"], hyp), 4))
        )
        if k % 200 == 0:
            print(k, "/", len(m), flush=True)
    j = m.merge(pd.DataFrame(rows), on="uid")
    j.to_csv(out, index=False)
    j["w"] = j["text"].str.replace(" ", "").str.len()
    g = j.groupby(["split", "located_by"]).apply(
        lambda x: pd.Series(
            {
                "clips": len(x),
                "cer_micro": (x["kaz_cer"] * x["w"]).sum() / x["w"].sum(),
                "cer_median": x["kaz_cer"].median(),
                "share_cer_gt_0.8": (x["kaz_cer"] > 0.8).mean(),
            }
        )
    )
    print(g.round(3))


if __name__ == "__main__":
    main()
