"""Step 2. Language detection: which of the speech is Even and which is Russian.

Our recogniser has learned to hear Even, so its inner layers already "know" which language sounds.
A logistic regression reads these layers and gives a score to every 0.2 s of speech: above zero it
sounds like Even, below zero like Russian. The scores are then turned into fragments.
"""

from pathlib import Path

import numpy as np

from .speech import FRAME, runs, speech_mask

STEP = 0.2  # seconds, the step of the scores
PER_STEP = 5  # frames in a step
CLASSIFIER = Path(__file__).parent / "data" / "language_classifier.npz"


class LanguageClassifier:
    """Weights trained in experiments/notebooks/even_speech_detection.ipynb."""

    def __init__(self, path=CLASSIFIER):
        with np.load(path) as stored:
            self.layers = stored["layers"].tolist()  # which layers of the recogniser it reads
            self.weight = stored["weight"].astype(np.float32)
            self.bias = float(stored["bias"])
            self.window = float(stored["window"])  # seconds

    def votes(self, states):
        """states: steps x (1024 per layer). One number per step."""
        return states @ self.weight

    def scores(self, votes, speech):
        """Average the votes over a window around each step. The weight of a step is its speech probability,
        so pauses do not count. Where nothing was computed, `speech` must be zero."""
        weight, half = np.where(speech > 0.1, speech, 0), round(self.window / STEP) // 2
        total = _sum_around(weight, half)
        mean = _sum_around(votes * weight, half) / np.maximum(total, 1e-6)
        return np.where(total > 0, mean + self.bias, -20.0)


def _sum_around(values, half):
    """The sum of every value with `half` neighbours on each side."""
    if not len(values):
        return values
    return np.convolve(np.pad(values, half), np.ones(2 * half + 1), "valid")


def per_step(prob, steps):
    """Frames of 40 ms -> steps of 0.2 s."""
    prob = np.pad(prob, (0, max(0, PER_STEP * steps - len(prob))))[: PER_STEP * steps]
    return prob.reshape(steps, PER_STEP).mean(1)


def speech_pieces(prob, longest=12.0, pause=0.8):
    """Cut speech into pieces of up to 12 s, at pauses: long pieces do not fit in the memory of a small graphics
    card. Returns the start and the end of each piece in steps of 0.2 s."""
    pieces = []
    for start, end in runs(speech_mask(prob, pause=0.2, margin=0.1)):
        start, end = start * FRAME, end * FRAME
        if pieces and start - pieces[-1][1] <= pause and end - pieces[-1][0] <= longest:
            pieces[-1][1] = end
        else:
            pieces.append([start, end])
    ready = [part for start, end in pieces for part in split_long(prob, start, end, longest)]
    return [(int(start / STEP), int(np.ceil(end / STEP))) for start, end in ready]


def split_long(prob, start, end, longest):
    """If there are no pauses, cut in the quietest place near the middle."""
    if end - start <= longest:
        return [(start, end)]
    first, last = int((start + 1.5) / FRAME), int((end - 1.5) / FRAME)
    from_middle = np.abs(np.linspace(-0.5, 0.5, last - first))
    middle = (first + int((prob[first:last] + 0.15 * from_middle).argmin())) * FRAME
    return split_long(prob, start, middle, longest) + split_long(prob, middle, end, longest)


def even_steps(evidence, speech, penalty):
    """The most plausible sequence of "Even" and "not Even" steps if every change of language costs `penalty`
    (the Viterbi algorithm). A single flash of Even inside Russian does not pay for two changes and disappears."""
    evidence = np.where(speech, evidence, 0) / 2
    even = other = 0.0  # the best totals of the paths that are now in Even and outside it
    came = np.zeros((len(evidence), 2), bool)  # whether the path has just come from the other state
    for i, value in enumerate(evidence):
        came[i] = other - penalty > even, even - penalty > other
        even, other = max(even, other - penalty) + value, max(other, even - penalty) - value
    result, now = np.zeros(len(evidence), bool), even > other
    for i in range(len(evidence) - 1, -1, -1):
        result[i] = now
        if came[i, 0 if now else 1]:
            now = not now
    return result & speech


def find_fragments(scores, prob, threshold=0.0, penalty=2.0, pause=0.6, shortest=0.3, longest=20.0):
    """Turn the scores into Even fragments: a list of (start, end) in seconds.

    threshold  a higher one keeps only the surest finds, a lower one finds more and makes more mistakes
    penalty    the price of a change of language, see even_steps
    pause      Even pieces with a shorter pause between them are joined into one fragment, seconds
    """
    steps = len(scores)
    mask = np.pad(speech_mask(prob), (0, max(0, PER_STEP * steps - len(prob))))[: PER_STEP * steps]
    speech = mask.reshape(steps, PER_STEP).any(1)
    even = even_steps(np.asarray(scores) - threshold, speech, penalty)
    russian = np.repeat(speech & ~even, PER_STEP) & mask
    fragments = []
    for start, end in runs(np.repeat(even, PER_STEP) & mask):
        last = fragments[-1] if fragments else None
        if (
            last
            and (start - last[1]) * FRAME <= pause
            and (end - last[0]) * FRAME <= longest
            and not russian[last[1] : start].any()
        ):
            last[1] = end
        else:
            fragments.append([start, end])
    parts = [part for start, end in fragments for part in split_long(prob, start * FRAME, end * FRAME, longest)]
    return [(start, end) for start, end in parts if end - start >= shortest]
