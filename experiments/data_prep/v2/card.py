"""Карточка датасета (README.md) для Hugging Face по собранным метаданным. Текст карточки на английском.

Запуск: python card.py <папка датасета>
"""

import os
import sys

import pandas as pd

CARD = """---
language:
- eve
task_categories:
- automatic-speech-recognition
pretty_name: Even speech from field elicitation (Bystraja dialect)
size_categories:
- 1K<n<10K
tags:
- even
- tungusic
- fieldwork
- language-documentation
---

# Even speech from field elicitation

Short clips of Even speech (`eve`, a Tungusic language) with transcriptions, for training and testing speech recognition. The speakers use the Bystraja dialect of Kamchatka. {clips} clips, {hours} hours, {speakers} speakers.

| Part | Clips | Minutes | Speakers |
| --- | --- | --- | --- |
{rows}

Nobody who speaks in dev or test speaks in train.

## How it was collected

The recordings were made during the Kamchatka expeditions of HSE University in 2019–2026 and come from its [Arctic Laboratory](https://hum.hse.ru/arctic/) (Научно-учебная лаборатория социогуманитарных исследований Севера и Арктики). Most of them are elicitation sessions of about an hour. A linguist asks in Russian how to say something, and the speaker answers in Even. Afterwards the linguists wrote down selected examples with glosses, a Russian translation and comments.

The clips were made from these recordings and transcripts:

1. Every transcribed example was located in its recording. If the transcript gives the time, we searched around it. If it does not, or if the time is wrong ({searched} clips), a speech recognition model searched the whole recording for the text.
2. The boundaries were refined by forced alignment (MMS_FA). Clips whose sound does not match the text were dropped. For dev and test this check is independent of our own models.
3. The transcriptions were brought to one alphabet. Linguists write morpheme boundaries, zero morphemes and variants, and one sound could be written in several ways. The `text` column has only what is actually said.

## Format

- `clips/`: WAV, 16 kHz, mono, 16 bit. The length is from {shortest} to {longest} s, with a median of {median} s.
- `clips.zip`: the same files in one archive, which downloads much faster.
- `metadata.csv`: one row per clip. `train.csv`, `dev.csv` and `test.csv` are its parts.
- `split_speakers.json`: codes of the speakers in dev and test.

An example:

| Column | Value |
| --- | --- |
| `text` | amaŋa awaddan |
| `transcription` | amaŋa awa-d-da-n |
| `gloss` | дедушка мыть-prog-nfut-3sg |
| `translation` | старик моется |

`text` is the target for speech recognition. It uses 31 letters: `' a b c d e f g h i j k l m n o p r s t u v w z č ŋ š ž ǯ ə ɲ`. The apostrophe marks soft consonants and is used only in Russian words.

| Other columns | Meaning |
| --- | --- |
| `uid`, `path`, `split`, `duration` | the clip: its number, file, part of the dataset, length in seconds |
| `comment` | the linguist's comment |
| `recording`, `abs_start`, `date`, `year` | the session and the place in it where the clip begins, in seconds |
| `consultants`, `speaker_hint` | codes of the speakers in the session; what was written before the example in the transcript (filled in 27 rows) |
| `source`, `src_file`, `ex_id` | the transcript the example comes from |
| `located_by` | how the example was found: by the time interval in the transcript (`interval`), by a single time mark (`point`) or by searching the recording (`search`) |
| `seen_text`, `seen_translation` | dev and test only: whether the same text or translation occurs in train |
| `flags`, `text_changed` | whether the transcript had several variants or words in brackets, and whether a variant other than the first was taken |
| `method`, `w2v_cost`, `qc_score`, `cps`, `max_gap`, `ctx_before`, `ctx_after` | technical results of the search and the checks |

## How to download

Press Agree on this page, then:

```bash
pip install huggingface_hub
hf auth login
hf download Futyn-Maker/even-asr-dataset metadata.csv clips.zip --repo-type dataset --local-dir even_asr_dataset
python -m zipfile -e even_asr_dataset/clips.zip even_asr_dataset
```

The revision `v1` is an earlier version, 2,090 clips and 1.63 hours. It is kept for repeating the first experiments.

## Links

- Model trained on this dataset: [Futyn-Maker/w2v-bert-2.0-even](https://huggingface.co/Futyn-Maker/w2v-bert-2.0-even).
- Program that finds and transcribes Even speech in whole recordings, experiments and the code that built this dataset: [harlamovads/even_ASR](https://github.com/harlamovads/even_ASR).
"""


def speakers(part):
    return len(set(",".join(part["consultants"]).split(",")))


def main():
    folder = sys.argv[1]
    clips = pd.read_csv(os.path.join(folder, "metadata.csv"))
    rows = []
    for name in ("train", "dev", "test"):
        part = clips[clips["split"] == name]
        rows.append(f"| {name} | {len(part):,} | {part['duration'].sum() / 60:.1f} | {speakers(part)} |")
    seconds = clips["duration"]
    card = CARD.format(
        rows="\n".join(rows),
        clips=f"{len(clips):,}",
        hours=f"{seconds.sum() / 3600:.1f}",
        speakers=speakers(clips),
        searched=f"{(clips['located_by'] == 'search').sum():,}",
        shortest=f"{seconds.min():.1f}",
        longest=f"{seconds.max():.1f}",
        median=f"{seconds.median():.1f}",
    )
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8", newline="\n") as file:
        file.write(card)
    print(card)


if __name__ == "__main__":
    main()
