"""Command line interface: even-asr recording.mp3"""

import argparse
import glob
import os
import sys
from pathlib import Path

from . import __version__

DESCRIPTION = """\
Find Even speech in field recordings, transcribe it and save the result as ELAN files.

A recording may be of any length and may mix Even with Russian: Russian speech is left out.
The ELAN file has the tiers "transcription", "gloss", "translation" and "comment". The first
one contains the fragments found, the others are empty, for a linguist to fill in."""

EXAMPLES = """\
examples:
  even-asr session.mp3                  save the result to session.eaf next to the recording
  even-asr session.mp3 -o result.eaf    choose another name
  even-asr day1.wav day2.wav -o eaf     process several recordings, save the results to the folder "eaf"
  even-asr session.mp3 --threshold 1    keep only the fragments that are surely Even

On the first run the speech recognition model (1.2 GB) is downloaded from Hugging Face."""


def build_parser():
    parser = argparse.ArgumentParser(
        prog="even-asr", description=DESCRIPTION, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", metavar="RECORDING",
                        help="audio or video file: mp3, wav, flac, m4a, mp4 and so on")
    parser.add_argument("-o", "--output", metavar="PATH",
                        help="name of the ELAN file, or a folder for the results "
                             "(default: next to the recording, under the same name)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the ELAN file if it already exists (by default the program stops, so that nobody's work is lost)")
    parser.add_argument("--threshold", type=float, default=0.0, metavar="X",
                        help="how sure the program must be that the speech is Even (default: 0). Higher values, such as 1 or 2, "
                             "keep only the surest fragments; lower ones, such as -1, find more Even but take more Russian for it")
    parser.add_argument("--device", metavar="NAME",
                        help='where to compute: "cuda" for an NVIDIA graphics card, "cpu" for the processor '
                             "(default: the graphics card if there is one)")
    parser.add_argument("--model", metavar="NAME",
                        help="another speech recognition model: a folder or a name on Hugging Face")
    parser.add_argument("--version", action="version", version=f"even-asr {__version__}")
    return parser


def expand(patterns):
    """The Windows command line passes "*.mp3" as it is, so the names are looked up here."""
    paths = []
    for pattern in patterns:
        found = [] if os.path.exists(pattern) else sorted(glob.glob(pattern))
        paths += [Path(name) for name in found or [pattern]]
    return paths


def plan(recordings, output, overwrite):
    """Pairs (recording, ELAN file). Raises ValueError if something is wrong, before any long work starts."""
    missing = [str(path) for path in recordings if not path.is_file()]
    if missing:
        raise ValueError("file not found: " + ", ".join(missing))
    if output is None:
        pairs = [(path, path.with_suffix(".eaf")) for path in recordings]
    elif len(recordings) > 1 or os.path.isdir(output) or output.endswith(("/", os.sep)):
        pairs = [(path, Path(output) / f"{path.stem}.eaf") for path in recordings]
    else:
        pairs = [(recordings[0], Path(output if output.lower().endswith(".eaf") else output + ".eaf"))]
    results = [str(result) for _, result in pairs]
    repeated = sorted({name for name in results if results.count(name) > 1})
    if repeated:
        raise ValueError("several recordings would be saved to the same file: " + ", ".join(repeated))
    existing = [name for name in results if os.path.exists(name)]
    if existing and not overwrite:
        raise ValueError(f"already exists: {', '.join(existing)}. Choose another name with -o or add --overwrite to replace")
    return pairs


def main(arguments=None):
    parser = build_parser()
    options = parser.parse_args(arguments)
    try:
        pairs = plan(expand(options.recordings), options.output, options.overwrite)
    except ValueError as error:
        parser.error(str(error))

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    import torch

    from .audio import SAMPLE_RATE, load_audio
    from .elan import write_eaf
    from .pipeline import Pipeline

    print("Loading the model...", flush=True)
    settings = dict(device=options.device, threshold=options.threshold, progress=True)
    pipeline = Pipeline(options.model, **settings) if options.model else Pipeline(**settings)
    if pipeline.recognizer.device.type == "cpu":
        print("Computing on the processor. With an NVIDIA graphics card it would be many times faster.", flush=True)

    failed = False
    for recording, result in pairs:
        try:
            result.parent.mkdir(parents=True, exist_ok=True)
            audio = load_audio(recording)
            print(f"{recording.name}, {len(audio) / SAMPLE_RATE / 60:.1f} min", flush=True)
            fragments = pipeline(audio)
            write_eaf(result, fragments, media=recording)
        except torch.cuda.OutOfMemoryError:
            sys.exit("error: not enough memory on the graphics card. Close other programs that use it or add --device cpu")
        except KeyboardInterrupt:
            sys.exit("\nStopped. The recordings processed before are already saved.")
        except (OSError, ValueError) as error:
            print(f"  error: {error}", file=sys.stderr)
            failed = True
            continue
        found = sum(fragment.end - fragment.start for fragment in fragments) / 60
        print(f"  Even fragments: {len(fragments)}, {found:.1f} min in total. Saved to {result}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
