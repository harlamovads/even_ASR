"""Шаг 3. Расшифровываем клипы с языковой моделью: два числа подбираем на dev, потом один раз считаем test.

    pip install --no-deps pyctcdecode pygtrie
    python lm/decode.py --emissions em.npz --data even_asr_dataset --lm lm/letters6.arpa --out letters_test_predictions.csv

Перебирает варианты готовый декодер pyctcdecode. Он рассчитан на словные модели, поэтому каждую букву
мы объявляем отдельным "словом", и та же программа работает с буквенной моделью.

Подбираем вес языковой модели (alpha) и добавку за каждую букву (beta, без неё модель любит короткие
ответы). Берём пару с лучшим CER на dev. Файл с ответами читает results/compare.py.

--words    словная модель (train_lm.py --words), для сравнения. Здесь подбирается ещё штраф за слова,
           которых нет в train (unk_score_offset)
"""
import argparse
import json
import logging
import math
import os
import sys

import numpy as np
import pandas as pd

logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
from pyctcdecode.alphabet import Alphabet
from pyctcdecode.decoder import BeamSearchDecoderCTC
from pyctcdecode.language_model import AbstractLanguageModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
from compare import lev

BLANK, UNK = "[PAD]", "[UNK]"
ALPHA, BETA = 0.65, 1.0  # подобраны на dev для нашей лучшей модели; для другой запустите этот скрипт и возьмите свои
LN10 = math.log(10)


class ArpaLM(AbstractLanguageModel):
    """Языковая модель из файла .arpa. Обычно pyctcdecode читает его через пакет kenlm, но этот пакет
    не собирается на Python 3.13 (Kaggle, Colab), поэтому читаем сами. Числа получаются те же."""

    def __init__(self, path, words=()):
        self.logp, self.backoff = {}, {}
        for line in open(path, encoding="utf-8"):
            x = line.rstrip("\n").split("\t")
            if len(x) > 1:
                gram = tuple(x[1].split(" "))
                self.logp[gram] = float(x[0]) * LN10
                self.backoff[gram] = float(x[2]) * LN10 if len(x) > 2 else 0.0
        self.n = max(map(len, self.logp))
        self.words = set(words)
        self.starts = {w[:k] for w in self.words for k in range(1, len(w) + 1)}
        self.reset_params(ALPHA, BETA)

    @property
    def order(self):
        return self.n

    def reset_params(self, alpha, beta, unk_score_offset=0.0):
        self.alpha, self.beta, self.unk = alpha, beta, unk_score_offset

    def get_start_state(self):
        return ("<s>",)

    def token_logp(self, state, token):
        """Если такого сочетания в текстах не было, укорачиваем контекст и платим за это штраф."""
        penalty = 0.0
        while state and state + (token,) not in self.logp:
            penalty += self.backoff.get(state, 0.0)
            state = state[1:]
        return penalty + self.logp.get(state + (token,), self.logp[("<unk>",)])

    def score(self, state, token, is_last_word=False):
        total = 0.0
        if token:
            unk = self.unk * LN10 if self.words and token not in self.words else 0.0
            total = self.alpha * (self.token_logp(state, token) + unk) + self.beta
            state = (state + (token,))[1 - self.n:]
        if is_last_word:
            total += self.alpha * self.token_logp(state, "</s>")
        return total, state

    def score_partial_token(self, part):
        """Для словной модели: штраф, если с этих букв не начинается ни одно известное слово."""
        return 0.0 if not self.words or part in self.starts else self.unk * max(1, len(part) / 6)


def build_decoder(vocab, lm, words=()):
    """vocab: словарь CTC-модели {буква: номер}, lm: файл .arpa, words: список слов, если модель словная"""
    special = {BLANK: "", UNK: "⁇"}
    if words:
        special["|"] = " "
    labels = [special.get(c, c if words else "▁" + c) for c in sorted(vocab, key=vocab.get)]
    return BeamSearchDecoderCTC(Alphabet.build_alphabet(labels), ArpaLM(lm, words))


def decode(decoder, logp, beam_width=50):
    """logp: логарифмы вероятностей одного клипа (кадры x символы) -> текст"""
    text = decoder.decode_beams(logp, beam_width=beam_width, prune_history=False)[0][0]
    if not decoder._language_model.words:  # буквы разделены пробелами, а пробел записан как "|"
        text = text.replace(" ", "").replace("|", " ")
    return " ".join(text.split())


def greedy(vocab, logp):
    """Без языковой модели: самая вероятная буква в каждом кадре."""
    letters, best = {i: c for c, i in vocab.items()}, logp.argmax(-1)
    keep = [i for k, i in enumerate(best) if (k == 0 or i != best[k - 1]) and letters[i] != BLANK]
    return " ".join("".join(letters[i] for i in keep).replace("|", " ").split())


def rates(refs, hyps):
    ce, we = sum(map(lev, refs, hyps)), sum(lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    return 100 * ce / sum(map(len, refs)), 100 * we / sum(len(r.split()) for r in refs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emissions", required=True, help="файл из emissions.py")
    ap.add_argument("--data", required=True, help="папка датасета, из неё нужен только metadata.csv")
    ap.add_argument("--lm", required=True, help="файл из train_lm.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", action="store_true")
    a = ap.parse_args()

    meta = pd.read_csv(os.path.join(a.data, "metadata.csv"), keep_default_na=False)
    if a.words:
        words = {w for t in meta[meta["split"] == "train"]["text"] for w in t.split()}
        grid = [dict(alpha=x, beta=y, unk_score_offset=u) for x in (0.2, 0.3, 0.5, 0.7) for y in (0.0, 1.0, 2.0, 3.0) for u in (-10.0, -5.0)]
    else:
        words = ()
        grid = [dict(alpha=x, beta=y) for x in (0.5, 0.65, 0.8, 1.0, 1.2) for y in (0.0, 0.5, 1.0, 1.5)]

    z = np.load(a.emissions)
    vocab = json.loads(str(z["vocab"]))
    decoder = build_decoder(vocab, a.lm, words)
    clips = {s: [z[u][:, :len(vocab)].astype(np.float32) for u in meta[meta["split"] == s]["uid"]] for s in ("dev", "test")}
    refs = {s: meta[meta["split"] == s]["text"].tolist() for s in ("dev", "test")}

    def report(split, params, hyps):
        name = " ".join(f"{k}={v:g}" for k, v in params.items()) if params else "без языковой модели"
        cer, wer = rates(refs[split], hyps)
        print(f"{split:5s}{name:42s} CER {cer:.2f}  WER {wer:.2f}", flush=True)
        return cer

    best = None
    report("dev", None, [greedy(vocab, p) for p in clips["dev"]])
    for params in grid:
        decoder.reset_params(**params)
        cer = report("dev", params, [decode(decoder, p) for p in clips["dev"]])
        if best is None or cer < best[0]:
            best = cer, params

    decoder.reset_params(**best[1])
    hyps = [decode(decoder, p) for p in clips["test"]]
    report("test", None, [greedy(vocab, p) for p in clips["test"]])
    report("test", best[1], hyps)
    pd.DataFrame({"uid": meta[meta["split"] == "test"]["uid"], "ref": refs["test"], "hyp": hyps}).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
