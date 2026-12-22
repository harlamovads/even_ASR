"""Единое написание эвенских слов латиницей лаборатории (правила согласованы с лабораторией).

В расшифровках один звук записан по-разному: `d'` и `ǯ`, `n'` и `ɲ`, `ɛ` и `e`, `ɣ`, `γ` и `g`, `q` и `k`,
а `ɨ` и `ɵ` стоят на месте разных гласных. Слово из транскрипции переводится в один алфавит:

    a b d e ə f g h i j k l m n ŋ ɲ o p r s š t u v w z ž č ǯ   (и ' c h в русских словах)

1. Буквы: d' -> ǯ, n' -> ɲ, ɛ -> e, ɣ/γ -> g, q -> k, ɸ -> f, x -> h, y -> j.
2. Русские слова и имена сохраняют апостроф, h и c (p'is'mo, pastuh, ulica). В эвенских словах апостроф не
   пишется (ul'ten -> ulten), h в начале слова тоже (hoja -> oja), c и ch -> č.
3. ɨ в суффиксе зависит от грамматики: в непрошедшем времени, деепричастиях и у частиц это ə (bi-d-dɨ-n
   'быть-prog-nfut-3sg' -> biddən), иначе i (nək-rɨ-n 'сделать-pst-3sg' -> nəkrin, men-dɨ 'себе' -> mendi).
4. ɨ и ɵ в корне: по списку lab_lexicon.tsv, если корня в нём нет, ɨ -> ə, ɵ -> u.
5. ø отдельной морфемой (olla-ŋ-ø-i) это нулевая морфема, а не гласный.
"""

import csv
import os
import re

LEXICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_lexicon.tsv")

# разные символы для одного и того же знака
SAME = {
    "γ": "ɣ",
    "ʂ": "š",
    "ʤ": "ǯ",
    "ø": "ɵ",
    "ө": "ɵ",
    "ӈ": "ŋ",
    "ɲ": "n'",
    "’": "'",
    "‘": "'",
    "ʼ": "'",
    "`": "'",
    "´": "'",
}
LETTERS = [
    ("n'", "ɲ"),
    ("d'", "ǯ"),
    ("ɛ", "e"),
    ("ɣ", "g"),
    ("q", "k"),
    ("ɸ", "f"),
    ("x", "h"),
    ("y", "j"),
]
RUSSIAN = re.compile(
    r"^(al'ek|al'oš|dar'j|ded'a|festi[a-z]*val'|fil'm|gran'ic|granic|doctor|holodil|ijul|kat'|k'itaj|kol'|kol'ask|"
    r"kolxoz|l'oš|mar'|mat'|morozh|mot'|načal'|nas't|ohotnik|ol'eg|ol'en[čt]|əl'ək|pal'in|pal'to|pastuh|pet'|"
    r"p'et'|p'irog|p'itr|p'?is'm|pol'in|praz'|pul's|r'it|samal'ot|semǯes'at|s't'en|šaxmat|šes'at|stul'|t'el'ef|"
    r"t'ot'|tr'et|učit|ulic|var'|vas')"
)
# суффиксы, которые пишутся одинаково при любом времени
FIXED = {"bɨ": "bə", "nnɨ": "nni", "kɨru": "kəru", "rɵčin": "ročin", "ɨka": "əka"}
SCHWA_TAGS = ("nfut", "cvb", "emph")  # здесь ɨ -> ə, в остальных суффиксах i


def _load(path=LEXICON):
    words, stems = {}, {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["kind"] == "stem":
                    stems[r["key"]] = r["spelling"]
                else:
                    words[(r["key"], r["gloss"])] = r["spelling"]
    return words, stems


WORDS, STEMS = _load()


def morphemes(token):
    """Слово транскрипции -> морфемы: 'olla-ŋ-ø-i' -> ['olla', 'ŋ', 'i']."""
    t = token.lower().replace("s̆", "š")
    parts = [p for p in re.split(r"[-=]", re.sub(r"[.∅⊘]", "", t)) if p]
    parts = [p for k, p in enumerate(parts) if not (p in ("ø", "Ø") and len(parts) > 1)]
    out = ["".join(SAME.get(c, c) for c in p) for p in parts]
    return [p for p in (re.sub(r"[^a-zəɨŋčšžǯɣɵɛɸ']", "", p) for p in out) if p]


def letters(s, russian=False, start=True):
    for a, b in LETTERS:
        s = s.replace(a, b)
    if not russian:
        s = s.replace("ch", "č").replace("c", "č").replace("'", "")
        if start:
            s = re.sub(r"^h", "", s)
    return s


def tense(gloss):
    """Время слова по всей глоссе, когда глоссы не ложатся на морфемы один к одному."""
    g = gloss.lower()
    if "ptc" in g:
        return "ptc"
    if "nfut" in g and "pst" not in g:
        return "nfut"
    return "pst" if "pst" in g else ""


def suffix_vowel(morphs, k, tags, gloss):
    """ɨ в k-й морфеме: ə или i."""
    tag = tags[k].lower() if k < len(tags) else tense(gloss)
    rest = "".join(morphs[k + 1:])
    if morphs[0] == "bi" and morphs[k] == "šɨ":
        return "i"  # bi-šɨ-m 'я есть' -> bišim
    if morphs[k] == "tɨ" and ("eat" in tag or (k >= len(tags) and "-eat" in gloss and k == 1)):
        return "i"  # -tɨ- 'есть (что-то)': ol-tɨ-rɨ-n -> oltirin
    if "ptc" in tag:
        return "i"
    if rest.startswith("wu"):
        return "i"  # -wu 1-го лица бывает только в прошедшем: bɨri-p-tɨ-wu -> bəriptiwu
    if rest == "m" and "pst" not in gloss.replace("nfut/pst", ""):
        return "ə"  # -m 1-го лица: непрошедшее, od-dɨ-m -> oddəm
    return "ə" if any(t in tag for t in SCHWA_TAGS) else "i"


def spell(morphs, tags=(), gloss=""):
    """Морфемы слова (и их глоссы, если известны) -> написание слова."""
    word = "".join(morphs)
    for key in ((word, gloss), (word, "")):
        if key in WORDS:
            return WORDS[key]
    russian = bool(RUSSIAN.match(word))
    out = []
    for k, m in enumerate(morphs):
        if k == 0:
            s = STEMS.get(m)
            if s is None:
                s = letters(m, russian).replace("ɨ", "ə").replace("ɵ", "u")
        else:
            s = FIXED.get(m) or letters(m, russian, start=False).replace("ɵ", "")
            if "ɨ" in s:
                s = s.replace("ɨ", suffix_vowel(morphs, k, tags, gloss))
        out.append(s)
    s = "".join(out)
    return s if russian else s.replace("'", "")


def spell_line(tokens, gloss=""):
    """Слова выбранного варианта транскрипции -> написания; глоссы берём, если они сопоставимы со словами."""
    g = str(gloss or "").replace("\n", " ").split()
    pairs = list(zip(tokens, g)) if len(g) == len(tokens) else [(t, "") for t in tokens]
    out = []
    for t, gl in pairs:
        ms = morphemes(t)
        if not ms:
            continue
        tags = [p for p in re.split(r"[-=]", gl) if p]
        out.append(spell(ms, tags if len(tags) == len(ms) else (), gl))
    return out
