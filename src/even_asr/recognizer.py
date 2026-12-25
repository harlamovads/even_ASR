"""Our speech recogniser, w2v-BERT 2.0 fine-tuned on Even. It is used twice: its inner layers tell
Even from Russian (step 2), its output gives the letters of the found fragments (step 3)."""

import json
import math
import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.nn.utils.parametrize import register_parametrization
from transformers import AutoFeatureExtractor, AutoModelForCTC
from transformers.utils import logging

from .audio import SAMPLE_RATE
from .language import PER_STEP, STEP
from .speech import FRAME

MODEL = "Futyn-Maker/w2v-bert-2.0-even"
REVISION = "v1.0"  # the language classifier was trained on the inner layers of exactly this version


class _StoredInHalf(torch.nn.Module):
    """Keep a weight in half precision and compute in full: the model takes 1.2 GB of video memory
    instead of 2.3, and the answers are the same."""

    def forward(self, weight):
        return weight.float()


class Recognizer:
    def __init__(self, model=MODEL, revision=None, device=None):
        """model: a name on Hugging Face or a folder. device: "cuda", "cpu"..., by default the graphics card if there is one."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        source = dict(revision=revision or REVISION) if model == MODEL else dict(revision=revision)
        logging.set_verbosity_error()
        self.model = AutoModelForCTC.from_pretrained(model, dtype=torch.float32, **source).eval()
        self.extractor = AutoFeatureExtractor.from_pretrained(model, **source)
        self.letters = _read_letters(model, source["revision"])
        if self.device.type == "cuda":
            for part in list(self.model.modules()):
                if isinstance(part, (torch.nn.Linear, torch.nn.Conv1d)):
                    part.weight.data = part.weight.data.half()
                    register_parametrization(part, "weight", _StoredInHalf(), unsafe=True)
        self.model.to(self.device)

    def _inputs(self, sound):
        """The length is rounded up to a whole second, so that the graphics card meets few different sizes."""
        seconds = max(1, math.ceil(len(sound) / SAMPLE_RATE))
        inputs = self.extractor(sound, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                padding="max_length", max_length=100 * seconds, truncation=False)
        return inputs.to(self.device)

    @torch.inference_mode()
    def states(self, sound, layers):
        """Hidden states of the chosen layers averaged over steps of 0.2 s: steps x (1024 per layer)."""
        encoder = self.model.wav2vec2_bert.encoder
        everything = encoder.layers
        encoder.layers = everything[: max(layers)]  # no need to compute further than the last layer we read
        try:
            states = self.model.wav2vec2_bert(**self._inputs(sound), output_hidden_states=True).hidden_states
        finally:
            encoder.layers = everything
        states = torch.cat([states[layer][0] for layer in layers], 1)
        per_step = PER_STEP * 2  # there are 50 hidden states in a second, twice as many as letters
        steps = min(len(states) // per_step, int(len(sound) / SAMPLE_RATE / STEP + 1e-6))
        return states[: per_step * steps].reshape(steps, per_step, -1).mean(1).cpu().numpy()

    @torch.inference_mode()
    def letter_log_probs(self, sound):
        """Logarithms of the probabilities of all letters every 40 ms: frames x letters."""
        logits = self.model(**self._inputs(sound)).logits[0]
        frames = max(1, math.ceil(len(sound) / SAMPLE_RATE / FRAME))
        return torch.log_softmax(logits[:frames, : len(self.letters)].float(), -1).cpu().numpy()


def _read_letters(model, revision):
    """The letters in the order of the model's output."""
    local = os.path.join(model, "vocab.json")
    path = local if os.path.isdir(model) else hf_hub_download(model, "vocab.json", revision=revision)
    with open(path, encoding="utf-8") as file:
        vocabulary = json.load(file)
    return sorted(vocabulary, key=vocabulary.get)
