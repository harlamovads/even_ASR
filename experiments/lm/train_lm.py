"""Шаг 2. Учим языковую модель: какая буква в эвенских текстах обычно идёт за предыдущими.

    python lm/train_lm.py --data even_asr_dataset --lmplz kenlm/build/bin/lmplz --out letters6.arpa

Так получен файл src/even_asr/data/letters6.arpa, с которым работает программа.

Модель помнит последние пять букв (6-граммы). Она буквенная, а не словная, потому что почти половины слов
из test в train нет: словная модель про них ничего не знает, а сочетания букв в новых словах те же.

Учим на текстах train. Предложения, которые дословно встречаются в dev или test, выбрасываем: разные
консультанты переводили одни и те же фразы, и иначе модель заранее знала бы часть ответов.

lmplz (программа KenLM) собирается один раз, на Kaggle, в Colab или на любом Linux:
    apt-get update && apt-get install -y libboost-all-dev
    git clone --depth 1 https://github.com/kpu/kenlm
    cmake -S kenlm -B kenlm/build && make -C kenlm/build -j4 lmplz

--extra              файл с дополнительными текстами, по предложению в строке
--words --order 2    словная модель, для сравнения
"""
import argparse
import os
import subprocess

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="папка датасета, из неё нужен только metadata.csv")
    ap.add_argument("--lmplz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--extra")
    a = ap.parse_args()

    meta = pd.read_csv(os.path.join(a.data, "metadata.csv"), keep_default_na=False)
    texts = meta[meta["split"] == "train"]["text"].tolist()
    if a.extra:
        texts += [line.strip() for line in open(a.extra, encoding="utf-8") if line.strip()]
    held_out = set(meta[meta["split"] != "train"]["text"])
    kept = [t for t in texts if t not in held_out]

    # буквы пишем через пробел, а сам пробел обозначаем "|", как в словаре модели
    lines = kept if a.words else [" ".join(t.replace(" ", "|")) for t in kept]
    arpa = subprocess.run([a.lmplz, "-o", str(a.order), "--discount_fallback", "-S", "1G"],
                          input="\n".join(lines).encode() + b"\n", stdout=subprocess.PIPE, check=True).stdout
    with open(a.out, "wb") as f:
        f.write(arpa)
    print(f"{len(kept)} предложений (выброшено {len(texts) - len(kept)}), {sum(len(t.split()) for t in kept)} слов -> {a.out}")


if __name__ == "__main__":
    main()
