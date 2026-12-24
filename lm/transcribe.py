"""Распознаём свои клипы: распознаватель вместе с языковой моделью.

    pip install torch transformers soundfile librosa pandas
    pip install --no-deps pyctcdecode pygtrie
    python lm/transcribe.py --model ПАПКА_МОДЕЛИ clip1.wav clip2.wav

На входе короткие клипы с эвенской фразой (WAV, FLAC, MP3, любая частота). Для каждого печатает имя файла
и текст латиницей лаборатории. С GPU быстрее, но работает и без неё.

--model         папка модели или её имя на Hugging Face
--lm            языковая модель, по умолчанию letters6.arpa из этой папки
--no-lm         только распознаватель, для сравнения
--alpha --beta  вес языковой модели и добавка за каждую букву, по умолчанию подобранные для нашей лучшей модели
"""
import argparse
import os

import librosa
import soundfile as sf

from decode import ALPHA, BETA, build_decoder, decode, greedy
from emissions import letter_logprobs, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def read_audio(path):
    wav, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    return wav if rate == 16000 else librosa.resample(wav, orig_sr=rate, target_sr=16000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm", default=os.path.join(HERE, "letters6.arpa"))
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--beta", type=float, default=BETA)
    a = ap.parse_args()

    model, fe, vocab = load_model(a.model)
    decoder = None if a.no_lm else build_decoder(vocab, a.lm)
    if decoder:
        decoder.reset_params(alpha=a.alpha, beta=a.beta)
    for path in a.clips:
        logp = letter_logprobs(model, fe, [read_audio(path)])[0][:, :len(vocab)]
        print(os.path.basename(path), decode(decoder, logp) if decoder else greedy(vocab, logp), sep="\t", flush=True)


if __name__ == "__main__":
    main()
