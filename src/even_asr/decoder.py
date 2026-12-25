"""Step 3. From the recogniser's letters to text, with the help of a letter language model.

The recogniser hesitates between similar letters when the sound is unclear. The language model has not heard
the sound, but it knows which letters usually follow each other in Even texts. The search below keeps the best
variants of the text and adds up both opinions: sound + ALPHA * letters + BETA for every letter.
"""

import math
from pathlib import Path

import numpy as np

LETTERS_LM = Path(__file__).parent / "data" / "letters6.arpa"
BLANK, SPACE, UNKNOWN = "[PAD]", "|", "[UNK]"
ALPHA, BETA = 0.65, 1.0  # chosen on the dev part of the dataset
NEVER = -math.inf


def add(a, b):
    """log(exp(a) + exp(b))"""
    if a < b:
        a, b = b, a
    return a if b == NEVER else a + math.log1p(math.exp(b - a))


class LetterModel:
    """An n-gram model from an .arpa file: how likely a letter is after the previous ones."""

    def __init__(self, path=LETTERS_LM):
        self.log_prob, self.backoff = {}, {}
        with open(path, encoding="utf-8") as file:
            for line in file:
                columns = line.rstrip("\n").split("\t")
                if len(columns) > 1:
                    letters = tuple(columns[1].split(" "))
                    self.log_prob[letters] = float(columns[0]) * math.log(10)
                    self.backoff[letters] = float(columns[2]) * math.log(10) if len(columns) > 2 else 0.0
        self.order = max(map(len, self.log_prob))
        self.known = {}

    def score(self, context, letter):
        """Logarithm of the probability. If the letters never met in this order, the context is shortened, with a penalty."""
        key = context, letter
        if key not in self.known:
            penalty = 0.0
            while context and context + (letter,) not in self.log_prob:
                penalty += self.backoff.get(context, 0.0)
                context = context[1:]
            found = self.log_prob.get(context + (letter,), self.log_prob[("<unk>",)])
            self.known[key] = penalty + found
        return self.known[key]

    def extend(self, context, letter):
        return (context + (letter,))[1 - self.order :]


class Decoder:
    def __init__(self, letters, lm=None, alpha=ALPHA, beta=BETA, beam=50, cut=5.0, spread=10.0):
        """letters: what each column of the recogniser's output means.

        beam    how many variants of the text to keep
        cut     letters with a log probability below -cut are not tried (except the best one)
        spread  variants worse than the best one by more than this are dropped
        """
        self.letters, self.lm = letters, lm or LetterModel()
        self.alpha, self.beta, self.beam, self.cut, self.spread = alpha, beta, beam, cut, spread
        self.blank = letters.index(BLANK)

    def __call__(self, log_probs):
        """log_probs: frames x letters -> text"""
        # For every variant: log probabilities that it ends in a pause and in a letter, the language model's
        # opinion about it, and the last letters, which the language model needs.
        variants = {"": (0.0, NEVER, 0.0, ("<s>",))}
        for row in np.asarray(log_probs, dtype=float):
            likely = np.flatnonzero(row >= -self.cut).tolist() or [int(row.argmax())]
            new = {}
            for text, (pause, letter, opinion, context) in variants.items():
                last = text[-1:]
                for i in likely:
                    p, symbol = float(row[i]), self.letters[i]
                    if i == self.blank:
                        self._put(new, text, add(pause, letter) + p, NEVER, opinion, context)
                        continue
                    if symbol == UNKNOWN:
                        continue
                    if symbol == last:  # the same letter goes on; for a double letter there must be a pause between
                        self._put(new, text, NEVER, letter + p, opinion, context)
                        p += pause
                    else:
                        p += add(pause, letter)
                    if p > NEVER:
                        more = self.alpha * self.lm.score(context, symbol) + self.beta
                        self._put(new, text + symbol, NEVER, p, opinion + more, self.lm.extend(context, symbol))
            ranked = sorted(new.items(), key=lambda item: -self._total(item[1]))[: self.beam]
            worst = self._total(ranked[0][1]) - self.spread
            variants = {text: state for text, state in ranked if self._total(state) >= worst}
        best = max(variants, key=lambda text: self._total(variants[text]) + self.alpha * self.lm.score(variants[text][3], "</s>"))
        return " ".join(best.replace(SPACE, " ").split())

    @staticmethod
    def _total(state):
        return add(state[0], state[1]) + state[2]

    @staticmethod
    def _put(variants, text, pause, letter, opinion, context):
        if text in variants:
            old = variants[text]
            pause, letter = add(old[0], pause), add(old[1], letter)
        variants[text] = (pause, letter, opinion, context)


def without_lm(log_probs, letters):
    """The most likely letter at every moment, without the language model."""
    best = np.asarray(log_probs).argmax(1).tolist()
    text = "".join(letters[i] for k, i in enumerate(best) if (k == 0 or i != best[k - 1]) and letters[i] not in (BLANK, UNKNOWN))
    return " ".join(text.replace(SPACE, " ").split())
