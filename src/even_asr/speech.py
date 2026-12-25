"""Step 1. Speech detection: where in the recording somebody is talking, in any language (Silero VAD)."""

from functools import lru_cache

import numpy as np

from .audio import SAMPLE_RATE

FRAME = 0.04  # seconds; the recogniser writes letters with the same step
BLOCK = 512 / SAMPLE_RATE  # seconds, the step of Silero


@lru_cache(maxsize=1)
def _silero():
    import torch

    threads = torch.get_num_threads()
    from silero_vad import load_silero_vad  # this import switches the whole of PyTorch to one thread

    torch.set_num_threads(threads)
    return load_silero_vad(sequence=True)  # the same answers as the usual mode, about ten times faster


def speech_probability(audio):
    """Probability of speech in every 40 ms of sound."""
    prob = _silero().audio_forward(np.ascontiguousarray(audio, dtype=np.float32), SAMPLE_RATE)
    frames = int(len(audio) / SAMPLE_RATE / FRAME) + 1
    return np.interp((np.arange(frames) + 0.5) * FRAME, (np.arange(len(prob)) + 0.5) * BLOCK, prob)


def runs(flags):
    """Starts and ends of consecutive True values."""
    change = np.diff(np.r_[0, np.asarray(flags, np.int8), 0])
    return list(zip(np.flatnonzero(change == 1).tolist(), np.flatnonzero(change == -1).tolist()))


def speech_mask(prob, on=0.5, off=0.35, pause=0.3, margin=0.08):
    """Which frames are speech. It starts when the probability reaches `on` and lasts until it falls below `off`;
    pauses shorter than `pause` seconds are closed, `margin` seconds are added at both ends."""
    joined = []
    for start, end in runs(prob >= off):
        if not (prob[start:end] >= on).any():
            continue
        if joined and start - joined[-1][1] <= round(pause / FRAME):
            joined[-1][1] = end
        else:
            joined.append([start, end])
    mask, extra = np.zeros(len(prob), bool), round(margin / FRAME)
    for start, end in joined:
        mask[max(0, start - extra) : end + extra] = True
    return mask
