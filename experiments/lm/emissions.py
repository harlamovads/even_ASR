"""Шаг 1. Прогоняем распознаватель по клипам и сохраняем, какие буквы он слышит в каждый момент.

Дальше все эксперименты с языковой моделью идут по этому файлу, и GPU больше не нужен.

    python lm/emissions.py --model model_kazakova_w2vbert2_lr2e5 --data even_asr_dataset --out em.npz

--model  папка модели из ноутбука дообучения или имя на Hugging Face
--data   папка датасета (metadata.csv и clips/)
В файле: по одной матрице логарифмов вероятностей на клип (кадры x символы, ключ uid) и словарь модели (vocab).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC


def load_model(name):
    """name: папка или имя на Hugging Face. Возвращает модель, подготовку звука и словарь {буква: номер}."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCTC.from_pretrained(name, dtype=torch.float32).to(device).eval()
    vocab_file = os.path.join(name, "vocab.json")
    if not os.path.exists(vocab_file):
        from huggingface_hub import hf_hub_download
        vocab_file = hf_hub_download(name, "vocab.json")
    return model, AutoFeatureExtractor.from_pretrained(name), json.load(open(vocab_file, encoding="utf-8"))


@torch.no_grad()
def letter_logprobs(model, fe, wavs, fp16=False):
    """wavs: список клипов, 16 кГц моно. На каждый клип матрица: кадры x символы, логарифмы вероятностей."""
    x = fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True).to(model.device)
    with torch.autocast(model.device.type, dtype=torch.float16, enabled=fp16):
        logits = model(**x).logits
    logp = torch.log_softmax(logits.float(), -1).cpu().numpy()
    # длину без паддинга считаем по маске: у w2v-BERT с адаптером кадр 40 мс, у wav2vec 2.0 20 мс
    share = x["attention_mask"].sum(1).cpu().numpy() / x["attention_mask"].shape[1]
    return [p[: max(1, int(np.ceil(len(p) * s)))] for p, s in zip(logp, share)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--batch-seconds", type=float, default=30, help="секунд аудио в батче; меньше, если не хватает памяти")
    ap.add_argument("--fp16", action="store_true", help="половинная точность: быстрее на T4")
    a = ap.parse_args()

    model, fe, vocab = load_model(a.model)
    meta = pd.read_csv(os.path.join(a.data, "metadata.csv"))
    meta = meta[meta.split.isin(a.splits)].sort_values("duration")
    out, batch, t0 = {}, [], time.time()

    def flush():
        wavs = [sf.read(os.path.join(a.data, r.path), dtype="float32", always_2d=True)[0].mean(1) for r in batch]
        for r, p in zip(batch, letter_logprobs(model, fe, wavs, a.fp16)):
            out[r.uid] = p.astype(np.float16)
        batch.clear()

    for r in meta.itertuples():
        if batch and r.duration * (len(batch) + 1) > a.batch_seconds:
            flush()
        batch.append(r)
    flush()
    bad = [u for u, p in out.items() if not np.isfinite(p.astype(np.float32)).all()]
    assert not bad, f"nan/inf в {len(bad)} клипах: запустите без --fp16"
    np.savez_compressed(a.out, vocab=json.dumps(vocab, ensure_ascii=False), **out)
    print(f"{len(out)} клипов, {meta.duration.sum() / 60:.1f} мин аудио за {(time.time() - t0) / 60:.1f} мин -> {a.out}")


if __name__ == "__main__":
    main()
