"""Quick checks that need neither the speech model nor recordings: pytest tests"""

import math
import wave
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from even_asr import cli
from even_asr.audio import load_audio
from even_asr.decoder import BLANK, Decoder, LetterModel, without_lm
from even_asr.elan import write_eaf
from even_asr.language import LanguageClassifier, find_fragments, per_step, speech_pieces
from even_asr.pipeline import Fragment

LETTERS = list("'abcdefghijklmnoprstuvwzčŋšžǯəɲ") + ["|", "[UNK]", BLANK]


def heard(text, doubt=None):
    """Probabilities as if the recogniser heard `text`; doubt = {position: (another letter, its probability)}."""
    rows = []
    for i, letter in enumerate(text.replace(" ", "|")):
        row = np.full(len(LETTERS), 1e-6)
        other, p = (doubt or {}).get(i, ("a", 0))
        row[LETTERS.index(letter)] = 1 - p
        row[LETTERS.index(other)] += p
        pause = np.full(len(LETTERS), 1e-6)
        pause[LETTERS.index(BLANK)] = 1
        rows += [row, row, pause]
    rows = np.array(rows)
    return np.log(rows / rows.sum(1, keepdims=True))


def test_decoder_returns_what_was_heard_clearly():
    for text in ("bi əwən bisəm", "mindu ekmu etewrin", "allan"):
        assert without_lm(heard(text), LETTERS) == text
        assert Decoder(LETTERS)(heard(text)) == text


def test_language_model_corrects_an_unlikely_letter():
    sound = heard("mindu ekmu etegrin", doubt={14: ("w", 0.4)})
    assert without_lm(sound, LETTERS) == "mindu ekmu etegrin"
    assert Decoder(LETTERS)(sound) == "mindu ekmu etewrin"


def test_letter_probabilities_add_up_to_one():
    lm = LetterModel()
    symbols = [gram[0] for gram in lm.log_prob if len(gram) == 1 and gram[0] != "<s>"]
    for context in (("<s>",), tuple("|biwə"), tuple("zzzzz")):
        assert sum(math.exp(lm.score(context, s)) for s in symbols) == pytest.approx(1, abs=0.01)


def speech_with(length, *even):
    """Speech without pauses, `length` seconds long, where the given stretches are Even: scores and speech probabilities."""
    scores = np.full(round(length / 0.2), -5.0)
    for start, end in even:
        scores[round(start / 0.2) : round(end / 0.2)] = 5
    return scores, np.ones(round(length / 0.04))


def test_fragments():
    assert find_fragments(*speech_with(10)) == []
    [(start, end)] = find_fragments(*speech_with(10, (2, 5)))
    assert (start, end) == pytest.approx((2, 5), abs=0.01)
    flash = speech_with(10, (2, 2.2))
    flash[0][10] = 1.5  # one uncertain step is not a fragment
    assert find_fragments(*flash) == []
    pause = speech_with(10, (2, 6))
    pause[1][round(3.8 / 0.04) : round(4.2 / 0.04)] = 0  # a short pause does not break a fragment, a long one does
    assert len(find_fragments(*pause)) == 1
    pause[1][round(3.4 / 0.04) : round(4.4 / 0.04)] = 0
    assert len(find_fragments(*pause)) == 2


def test_long_speech_is_cut():
    parts = find_fragments(*speech_with(100, (10, 90)))
    assert all(end - start <= 20 for start, end in parts)
    assert parts[0][0] == pytest.approx(10, abs=0.01) and parts[-1][1] == pytest.approx(90, abs=0.01)
    pieces = speech_pieces(np.ones(round(100 / 0.04)))
    assert max(end - start for start, end in pieces) * 0.2 <= 12.4
    assert {step for start, end in pieces for step in range(start, end)} >= set(range(500))


def test_classifier_averages_over_a_window():
    classifier = LanguageClassifier()
    assert len(classifier.weight) == 1024 * len(classifier.layers)
    rng = np.random.default_rng(0)
    votes, speech = rng.normal(size=100), per_step(rng.uniform(0.2, 1, 500), 100)
    half = round(classifier.window / 0.2) // 2
    around = slice(50 - half, 50 + half + 1)
    expected = np.average(votes[around], weights=speech[around]) + classifier.bias
    assert classifier.scores(votes, speech)[50] == pytest.approx(expected)
    assert classifier.scores(votes, np.zeros(100)).max() < -10
    for steps in range(12):  # sounds shorter than the window
        scores = classifier.scores(votes[:steps], speech[:steps])
        assert len(scores) == steps
        assert isinstance(find_fragments(scores, np.ones(5 * steps)), list)


def test_elan_file(tmp_path):
    sound = tmp_path / "запись 1.mp3"
    write_eaf(tmp_path / "запись 1.eaf", [Fragment(3.2, 4, "bi <əwən> & hi"), Fragment(0.5, 1.25, "ǯuu")], media=sound)
    root = ET.parse(tmp_path / "запись 1.eaf").getroot()
    assert [tier.get("TIER_ID") for tier in root.iter("TIER")] == ["transcription", "gloss", "translation", "comment"]
    assert [value.text for value in root.iter("ANNOTATION_VALUE")] == ["ǯuu", "bi <əwən> & hi"]
    assert [slot.get("TIME_VALUE") for slot in root.iter("TIME_SLOT")] == ["500", "1250", "3200", "4000"]
    media = root.find("HEADER/MEDIA_DESCRIPTOR")
    assert media.get("RELATIVE_MEDIA_URL") == "./запись 1.mp3" and media.get("MEDIA_URL").startswith("file:///")


def write_tone(path, seconds=2.5, rate=44100):
    """A stereo file with a tone of 440 Hz."""
    tone = np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate) * 0.5
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.stack([tone, tone], 1) * 32767).astype("<i2").tobytes())


def test_any_sound_becomes_16_khz_mono(tmp_path):
    write_tone(tmp_path / "stereo.wav")
    sound = load_audio(tmp_path / "stereo.wav")
    assert len(sound) == pytest.approx(2.5 * 16000, abs=20) and sound.dtype == np.float32
    assert np.abs(np.fft.rfft(sound[:16000])).argmax() == 440
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "nothing.wav")
    (tmp_path / "text.mp3").write_text("this is not a sound")
    with pytest.raises(ValueError):
        load_audio(tmp_path / "text.mp3")


def test_names_of_results(tmp_path):
    a, b = tmp_path / "a.mp3", tmp_path / "b.x.wav"
    a.touch(), b.touch()
    assert cli.plan([a, b], None, False) == [(a, tmp_path / "a.eaf"), (b, tmp_path / "b.x.eaf")]
    assert cli.plan([a], str(tmp_path / "other"), False) == [(a, tmp_path / "other.eaf")]
    assert cli.plan([a], str(tmp_path), False) == [(a, tmp_path / "a.eaf")]
    assert cli.plan([a, b], str(tmp_path / "new"), False)[1] == (b, tmp_path / "new" / "b.x.eaf")
    assert cli.expand([str(tmp_path / "*.mp3")]) == [a]
    (tmp_path / "a.eaf").touch()  # an existing file is never replaced without --overwrite
    with pytest.raises(ValueError, match="--overwrite"):
        cli.plan([a], None, False)
    assert cli.plan([a], None, True) == [(a, tmp_path / "a.eaf")]
    with pytest.raises(ValueError, match="same file"):
        cli.plan([a, tmp_path / "a.mp3"], str(tmp_path / "new"), False)
    with pytest.raises(ValueError, match="not found"):
        cli.plan([tmp_path / "c.mp3"], None, False)


def test_command_line(tmp_path, monkeypatch, capsys):
    class Stub:  # instead of the real pipeline, which needs the model
        recognizer = SimpleNamespace(device=SimpleNamespace(type="cpu"))

        def __init__(self, *model, **settings):
            assert settings["threshold"] == 1.5

        def __call__(self, audio):
            return [Fragment(0.5, 1.5, "bi əwən bisəm")]

    monkeypatch.setattr("even_asr.pipeline.Pipeline", Stub)
    write_tone(tmp_path / "good.wav")
    (tmp_path / "bad.mp3").write_text("this is not a sound")
    with pytest.raises(SystemExit) as end:  # a damaged recording does not stop the others
        cli.main([str(tmp_path / "bad.mp3"), str(tmp_path / "good.wav"), "--threshold", "1.5"])
    assert end.value.code == 1 and "bad.mp3" in capsys.readouterr().err
    assert not (tmp_path / "bad.eaf").exists()
    assert "bi əwən bisəm" in (tmp_path / "good.eaf").read_text(encoding="utf-8")
