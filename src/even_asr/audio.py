"""Reading sound from audio and video files."""

from pathlib import Path

import av
import numpy as np

SAMPLE_RATE = 16000
AT_ONCE = 500_000  # samples converted at a time


def load_audio(path):
    """Read any common audio or video file as mono sound at 16 kHz: a float32 array with values from -1 to 1."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    parts, collected = [], av.AudioFifo()
    converter = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

    def convert(frame):
        parts.extend(part.to_ndarray()[0] for part in converter.resample(frame))

    try:
        with _open(path) as container:
            if not container.streams.audio:
                raise ValueError(f"no sound in the file: {path}")
            for packet in container.demux(container.streams.audio[0]):
                try:
                    frames = packet.decode()
                except av.InvalidDataError:  # a damaged piece of the file: skip it, like most players do
                    continue
                for frame in frames:
                    frame.pts = None
                    collected.write(frame)
                if collected.samples >= AT_ONCE:
                    convert(collected.read())
            if collected.samples:
                convert(collected.read())
            if parts:
                convert(None)  # the last samples, which the converter still holds
    except av.FFmpegError as error:
        raise ValueError(f"cannot read the sound from {path}: {error}") from error
    if not parts:
        raise ValueError(f"no sound in the file: {path}")
    return np.concatenate(parts).astype(np.float32) / 32768


def _open(path):
    try:  # older versions of PyAV stop at tags that are not in UTF-8, unless told to ignore them
        return av.open(path, metadata_errors="ignore")
    except TypeError:  # newer versions have no such option and do not need it
        return av.open(path)
