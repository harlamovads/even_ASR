"""Сравнение шести детекторов речи на отрывках наших записей, шаг 1 ноутбука notebooks/even_speech_detection.ipynb.

    pip install silero-vad fireredvad ten-vad webrtcvad-wheels onnxruntime scikit-learn "gigaam @ git+https://github.com/salute-developers/GigaAM"
    python speech_detectors.py <папка с записями> <папка с таблицами>

В первой папке лежат записи audio16k/<rid>.flac и то, что услышали на них наша модель и MMS_FA (em/<rid>.npz, их делает
data_prep/v2/emissions_job.py). Во второй таблицы из prepare_tables.py и ответы GigaAM (russian/<rid>.npz, шаг 2 ноутбука).
Модели FireRedVAD и pyannote-segmentation-3.0 (onnx-community) нужно скачать с Hugging Face в папку models рядом с таблицами.
Результат: vad_benchmark/table.csv.
"""

import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from sklearn.metrics import roc_auc_score

SR = 16000
GRID = 0.02  # все ответы переводим на сетку 20 мс
MINUTES = 10  # длина отрывка из каждой записи
FILES = {"pyannote 3.0": "pyannote", "GigaAM VAD": "gigaam", "FireRedVAD": "firered", "Silero 6.3": "silero",
         "TEN VAD": "ten", "WebRTC": "webrtc3"}
THRESHOLDS = (242, 230, 217, 204, 191, 179, 166, 153, 140, 128, 115, 102, 89, 77, 64, 51, 38, 25, 12, 5, 1)


# Каждый детектор возвращает вероятность речи, шаг между значениями (с) и время, к которому относится первое значение (с).
def silero(audio, cache):
    from silero_vad import load_silero_vad
    return load_silero_vad(sequence=True).audio_forward(audio), 0.032, 0.016


def gigaam(audio, cache):
    import gigaam as package
    model = package.load_model("vad", device="cpu", download_root=str(cache / "models/gigaam"))
    return model.speech_probs(torch.from_numpy(audio)).numpy(), 0.04, 0.02


def firered(audio, cache):
    from fireredvad import FireRedVad, FireRedVadConfig
    model = FireRedVad.from_pretrained(str(cache / "models/FireRedVAD/VAD"), FireRedVadConfig())
    with torch.inference_mode():
        return model.detect((audio * 32767).astype(np.int16), do_postprocess=False)[1].numpy(), 0.01, 0.005


def ten(audio, cache):
    from ten_vad import TenVad
    model, pcm = TenVad(256, 0.5), (audio * 32767).astype(np.int16)
    return np.array([model.process(pcm[i:i + 256])[0] for i in range(0, len(pcm) - 255, 256)]), 0.016, 0.008


def webrtc(audio, cache):
    import webrtcvad
    model, pcm = webrtcvad.Vad(3), (audio * 32767).astype(np.int16)
    answers = [float(model.is_speech(pcm[i:i + 480].tobytes(), SR)) for i in range(0, len(pcm) - 479, 480)]
    return np.convolve(answers, np.ones(11) / 11, "same"), 0.03, 0.015  # ответ «да/нет», поэтому сглаживаем


def pyannote(audio, cache, window=10, hop=5, frame=270 / SR):
    """Окна по 10 с внахлёст, вероятность речи = 1 - вероятность «никто не говорит»."""
    import onnxruntime
    model = onnxruntime.InferenceSession(str(cache / "models/pyannote_seg3/onnx/model.onnx"))
    starts = range(0, max(1, len(audio) - window * SR + hop * SR), hop * SR)
    padded = np.pad(audio, (0, max(0, starts[-1] + window * SR - len(audio))))
    total = np.zeros(int(len(padded) / SR / frame) + 700)
    weight = np.zeros_like(total)
    for s in starts:
        logits = model.run(None, {"input_values": padded[None, None, s:s + window * SR]})[0][0]
        speech = 1 - np.exp(logits[:, 0]) / np.exp(logits).sum(-1)
        bell, k = np.hamming(len(speech)) + 0.01, round(s / SR / frame)
        total[k:k + len(speech)] += speech * bell
        weight[k:k + len(speech)] += bell
    used = weight > 0
    return total[used] / weight[used], frame, 495 / SR


class Benchmark:
    def __init__(self, work, cache):
        self.work, self.cache = Path(work), Path(cache)
        self.clips = {rid: g for rid, g in pd.read_csv(self.cache / "clips.csv").groupby("rid")}
        table = pd.read_csv(self.cache / "recordings.csv")
        self.seconds = table.set_index("rid")["seconds"]
        chosen = table.loc[table["split"] != "test", "rid"]
        self.excerpts = pd.DataFrame([(rid, self.best_excerpt(rid)) for rid in chosen], columns=["rid", "start"])

    def best_excerpt(self, rid):
        """Десять минут записи, в которые попадает больше всего известных эвенских клипов."""
        c, length = self.clips[rid], 60 * MINUTES
        starts = [max(0, min(s - 5, self.seconds[rid] - length)) for s in c["cut_from"]]
        inside = [((c["cut_from"] >= s) & (c["cut_to"] <= s + length)).sum() for s in starts]
        return starts[int(np.argmax(inside))]

    def stored(self, name, compute):
        path = self.cache / "vad_benchmark" / f"{name}.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **compute())
        return np.load(path)

    def run(self, detector):
        """Вероятность речи на всех отрывках, в целых числах 0-255."""
        result, spent = {}, 0
        for rid, start in self.excerpts.values:
            path = self.work / "audio16k" / f"{rid}.flac"
            audio = sf.read(path, start=int(start * SR), frames=60 * MINUTES * SR, dtype="float32")[0]
            t = time.time()
            prob, step, first = detector(audio, self.cache)
            spent += time.time() - t
            grid = (np.arange(len(audio) // 320) + 0.5) * GRID
            result[rid] = (np.interp(grid, first + np.arange(len(prob)) * step, prob) * 255).round().astype(np.uint8)
        return dict(result, speed=60 * MINUTES * len(result) / spent, threads=torch.get_num_threads())

    def letters_written(self, rid, start, n):
        """Где три распознавателя (MMS_FA, наш и GigaAM) пишут буквы: три строки по n кадров."""
        stored, first = np.load(self.work / "em" / f"{rid}.npz"), int(start / GRID)
        ours = stored["w2v"]
        blank = np.bincount(ours[::7].argmin(1)).argmax()
        mms = stored["fa"][first:first + n]
        ours = ours[first // 2:(first + n) // 2 + 1].argmin(1) != blank
        russian = whole_recording(np.load(self.cache / "russian" / f"{rid}.npz"))[first // 2:(first + n) // 2 + 1].argmin(1)
        result = np.zeros((3, n), bool)
        for row, flags in enumerate([mms[:, 1:].min(1) < mms[:, 0], np.repeat(ours, 2), np.repeat((russian != 60) & (russian != 0), 2)]):
            result[row, :min(n, len(flags))] = flags[:n]
        return result

    def reference(self):
        """Где на самом деле речь: хотя бы два распознавателя из трёх пишут буквы. Где молчат все три, речи нет."""
        speech, even = [], []
        for rid, start in self.excerpts.values:
            end = min(start + 60 * MINUTES, self.seconds[rid])
            n = int((end - start) / GRID)
            written = self.letters_written(rid, start, n)
            votes = sum(widen(w, 5).astype(int) for w in written)
            speech.append(np.where(votes >= 2, 1, np.where(~widen(written.any(0), 25), 0, -1)))
            known = np.zeros(n, bool)
            for c in self.clips[rid].itertuples():
                if c.cut_from >= start and c.cut_to <= start + 60 * MINUTES:
                    known[int((c.start - start) / GRID):int((c.end - start) / GRID) + 1] = True
            even.append(known & widen(written[0] | written[1], 5))
        return dict(speech=np.concatenate(speech), even=np.concatenate(even), n=np.array([len(s) for s in speech]))

    def compare(self, against="Silero 6.3", keep=99, repeats=1000):
        """Порог у каждого детектора такой, чтобы сохранить 99% эвенской речи. Интервалы: пересэмплируем записи."""
        detectors = dict(pyannote=pyannote, gigaam=gigaam, firered=firered, silero=silero, ten=ten, webrtc3=webrtc)
        answers = {name: self.stored(file, lambda: self.run(detectors[file])) for name, file in FILES.items()}
        ref = self.stored("reference", self.reference)
        speech, even, lengths = ref["speech"], ref["even"], ref["n"]
        owner, size = np.repeat(np.arange(len(lengths)), lengths), len(lengths)  # из какой записи каждый кадр
        draws = np.random.default_rng(0).multinomial(size, np.full(size, 1 / size), repeats)
        sets = np.vstack([np.ones(size), draws])  # первая строка: каждая запись по разу

        def share(part, whole):
            return 100 * (sets @ np.bincount(owner, part)) / (sets @ np.bincount(owner, whole))

        rows, values, known = [], {}, speech >= 0
        for name, stored in answers.items():
            prob = [np.pad(stored[rid], (0, max(0, n - len(stored[rid]))))[:n] for rid, n in zip(self.excerpts["rid"], lengths)]
            prob, curve = np.concatenate(prob), []
            for threshold in THRESHOLDS:
                kept = smooth(prob >= threshold)
                curve.append((share(kept & even, even), share(kept, np.ones(len(kept))), share(kept & (speech == 0), speech == 0)))
            curve = np.array(curve)
            values[name] = np.array([[np.interp(keep, curve[:, 0, s], curve[:, i, s]) for s in range(len(sets))] for i in (1, 2)])
            speed = float(stored["speed"]) / int(stored["threads"])
            rows.append((name, roc_auc_score(speech[known], prob[known]), *values[name][:, 0], speed))
        table = pd.DataFrame(rows, columns=["детектор", "AUC", "остаётся звука, %", "тишина принята за речь, %", "скорость на 1 ядре"])
        for i, column in enumerate(("звука больше, чем у Silero, п. п.", "тишины больше, чем у Silero, п. п.")):
            extra = [values[name][i] - values[against][i] for name in table["детектор"]]
            table[column] = [f"{e[0]:+.1f} [{np.quantile(e[1:], 0.025):+.1f}; {np.quantile(e[1:], 0.975):+.1f}]" if e.any() else "" for e in extra]
        return table


def whole_recording(stored):
    """Ответ GigaAM на всей записи. Для train он посчитан только в нужных окнах по 30 с, остальное заполняем тишиной."""
    if "k" not in stored:
        return stored["q"]
    k, q = stored["k"], stored["q"].reshape(-1, 750, 61)
    full = np.full((k.max() + 1, 750, 61), 255, np.uint8)
    full[:, :, 60] = 0
    full[k] = q
    return full.reshape(-1, 61)


def widen(flags, frames):
    return maximum_filter1d(flags.astype(np.uint8), 2 * frames + 1) > 0


def smooth(flags):
    """Одна обработка для всех: закрываем паузы короче 0,4 с, выбрасываем всплески короче 0,1 с, добавляем по 0,1 с по краям."""
    flags = minimum_filter1d(maximum_filter1d(flags.astype(np.uint8), 21), 21)
    flags = maximum_filter1d(minimum_filter1d(flags, 5), 5)
    return maximum_filter1d(flags, 11) > 0


def compare_detectors(work, cache):
    return Benchmark(work, cache).compare()


if __name__ == "__main__":
    result = compare_detectors(sys.argv[1], sys.argv[2])
    result.to_csv(Path(sys.argv[2]) / "vad_benchmark" / "table.csv", index=False)
    print(result.to_string())
