"""The whole way from a field recording to transcribed Even fragments."""

from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from .audio import SAMPLE_RATE, load_audio
from .decoder import Decoder
from .language import STEP, LanguageClassifier, find_fragments, per_step, speech_pieces
from .recognizer import MODEL, Recognizer
from .speech import speech_probability

MARGIN = 0.3  # seconds of sound added on both sides of a fragment before recognition


@dataclass
class Fragment:
    """A piece of Even speech: start and end in seconds, transcription."""

    start: float
    end: float
    text: str


class Pipeline:
    """Finds Even speech in a recording and transcribes it.

    >>> pipeline = Pipeline()
    >>> for fragment in pipeline("recording.mp3"):
    ...     print(fragment.start, fragment.end, fragment.text)

    model      the recogniser: a name on Hugging Face or a folder
    device     "cuda" or "cpu"; by default the graphics card if there is one
    threshold  how sure the pipeline must be that the speech is Even. The default is 0. Higher values (1, 2) leave
               only the surest fragments, lower ones (-1, -2) find more Even but also take more Russian for it
    progress   show progress bars
    """

    def __init__(self, model=MODEL, device=None, threshold=0.0, progress=False):
        self.threshold, self.progress = threshold, progress
        self.recognizer = Recognizer(model, device=device)
        self.classifier = LanguageClassifier()
        self.decoder = Decoder(self.recognizer.letters)

    def __call__(self, recording):
        """recording: a path to an audio or video file, or an array of samples (mono, 16 kHz). Returns a list of Fragment."""
        audio = recording if isinstance(recording, np.ndarray) else load_audio(recording)
        with self._bar("finding speech", len(audio) / SAMPLE_RATE):
            speech = speech_probability(audio)
        fragments = find_fragments(self.language_scores(audio, speech), speech, self.threshold)
        texts = self.transcribe([self.cut(audio, start, end) for start, end in fragments])
        return [Fragment(start, end, text) for (start, end), text in zip(fragments, texts) if text]

    def language_scores(self, audio, speech):
        """A score for every 0.2 s: above zero it sounds like Even, below zero like Russian."""
        steps = int(len(audio) / SAMPLE_RATE / STEP)
        votes, heard = np.zeros(steps, np.float32), np.zeros(steps, bool)
        pieces = [(start, min(end, steps)) for start, end in speech_pieces(speech) if start < steps]
        for start, end in self._from_short_to_long(pieces, "finding Even", lambda piece: (piece[1] - piece[0]) * STEP):
            sound = audio[round(start * STEP * SAMPLE_RATE) : round(end * STEP * SAMPLE_RATE)]
            states = self.recognizer.states(sound, self.classifier.layers)
            votes[start : start + len(states)] = self.classifier.votes(states)
            heard[start : start + len(states)] = True
        return self.classifier.scores(votes, per_step(speech, steps) * heard)

    def transcribe(self, sounds):
        """Transcribe short sounds (mono, 16 kHz) with Even speech."""
        texts = [""] * len(sounds)
        for i, sound in self._from_short_to_long(enumerate(sounds), "transcribing", lambda item: len(item[1]) / SAMPLE_RATE):
            texts[i] = self.decoder(self.recognizer.letter_log_probs(sound))
        return texts

    @staticmethod
    def cut(audio, start, end, margin=MARGIN):
        return audio[max(0, round((start - margin) * SAMPLE_RATE)) : round((end + margin) * SAMPLE_RATE)]

    def _from_short_to_long(self, items, name, seconds):
        """Sounds of similar length go one after another: this way less video memory is needed."""
        items = sorted(items, key=seconds)
        with self._bar(name, sum(map(seconds, items))) as bar:
            for item in items:
                yield item
                bar.update(seconds(item))

    def _bar(self, name, seconds):
        """Shows how much of the sound is done."""
        look = "{desc:<16}{percentage:3.0f}%|{bar:30}| {elapsed} < {remaining}"
        total = seconds + 1e-6  # the parts add up with rounding errors and must not go over 100%
        return tqdm(total=total, desc=f"  {name}", disable=not self.progress, leave=False, bar_format=look)
