"""Generates the two Kaggle notebooks (fine-tuning experiments and baseline evaluation).
python build_notebooks.py  ->  even_asr_finetune.ipynb, even_asr_baseline_eval.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s): return nbf.v4.new_markdown_cell(s.strip("\n"))
def code(s): return nbf.v4.new_code_cell(s.strip("\n"))


def save(cells, name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True},
    }
    path = os.path.join(HERE, name)
    nbf.write(nb, path)
    print("written", path)


# ---------------------------------------------------------------------------
# shared code
# ---------------------------------------------------------------------------
FIND_DATA = r'''
import glob, os
# датасет even_asr_dataset, загруженный в Kaggle как Dataset (zip Kaggle распакует сам)
_found = sorted(glob.glob("/kaggle/input/**/metadata.csv", recursive=True))
_found = [p for p in _found if os.path.isdir(os.path.join(os.path.dirname(p), "clips"))]
assert _found, "Не нашли metadata.csv + clips/ в /kaggle/input: добавьте датасет через Add Input"
DATA_DIR = os.path.dirname(_found[0])
OUT_DIR = "/kaggle/working"
print("DATA_DIR =", DATA_DIR)
'''

TEXT_UTILS = r'''
import re, unicodedata
import jiwer

def clean_lab(t):
    """Строка в латинице лаборатории -> вид для метрик: NFC, нижний регистр, без пунктуации."""
    t = unicodedata.normalize("NFC", str(t)).lower().replace("’", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(^|\s)'+|'+(\s|$)", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# Упрощённый алфавит: склеиваем различия, которые эвенская кириллица (выход моделей Казаковой)
# не передаёт или передаёт ненадёжно. Нужен, чтобы честно сравнивать с бейзлайнами.
REDUCE = {"ə": "e", "ɛ": "e", "ɵ": "o", "ɣ": "g", "v": "w", "ǯ": "d", "ž": "d", "q": "k", "x": "h",
          "'": ""}

def reduce_lab(t):
    return re.sub(r"\s+", " ", "".join(REDUCE.get(c, c) for c in clean_lab(t))).strip()

# эвенская кириллица -> латиница лаборатории (приблизительно, см. описание в начале ноутбука)
_CYR = {"а": "a", "б": "b", "в": "w", "г": "g", "д": "d", "ж": "ž", "з": "z", "и": "i", "й": "j",
        "к": "k", "л": "l", "м": "m", "н": "n", "ӈ": "ŋ", "о": "o", "ө": "ɵ", "ӫ": "ɵ", "п": "p",
        "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "č", "ш": "š",
        "щ": "šč", "ы": "ɨ", "э": "e", "ӣ": "i", "ӯ": "u", "ā": "a", "ē": "e", "ɵ": "ɵ"}
_IOT = {"е": "e", "ё": "o", "ю": "u", "я": "a"}
_PAL = set("длнт")
_VOW = set("аеёиоөӫуыэюяӣӯ")

def cyr2lab(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    out, prev, i = [], " ", 0
    while i < len(s):
        c = s[i]; nxt = s[i + 1] if i + 1 < len(s) else " "
        if c == "д" and nxt == "ж":
            out.append("ǯ"); prev = "ж"; i += 2; continue
        if c in _IOT:
            v = _IOT[c]
            if prev in _VOW or prev in "ьъ" or not prev.isalpha():
                out.append("j" + v)
            elif prev in _PAL:
                out.append("'" + v)
            else:
                out.append(v)
        elif c == "ь":
            if prev in _PAL and nxt not in _IOT:
                out.append("'")
        elif c == "ъ":
            pass
        else:
            out.append(_CYR.get(c, c))
        prev = c; i += 1
    return clean_lab("".join(out))

def clean_cyr(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def scores(refs, hyps):
    """CER/WER по корпусу (сумма правок / сумма длин), пустые референсы выкидываем."""
    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    return {"CER": round(100 * jiwer.cer(r, h), 2), "WER": round(100 * jiwer.wer(r, h), 2), "n": len(r)}

for s in ["би куӈарыпч ырыгыр бишиву этыкэнуми", "ордула биддёттым", "тар нан тадук эмниву нанда ортэки дюду"]:
    print(s, "->", cyr2lab(s), "->", reduce_lab(cyr2lab(s)))
'''

# ---------------------------------------------------------------------------
# notebook 1: fine-tuning
# ---------------------------------------------------------------------------
ft = []
ft.append(md(r'''
# Эвенский ASR: своё дообучение на наших данных

Сравниваем три способа дообучения на размеченных фрагментах полевой элицитации (быстринский говор):

| Эксперимент | Модель | Что обучаем | lr |
|---|---|---|---|
| `mms1b_adapter` | `facebook/mms-1b-all` | только адаптеры (~2M параметров) и выходной слой | 1e-3 |
| `w2vbert2_full` | `facebook/w2v-bert-2.0` | всю модель (600M) | 5e-5 |
| `xlsr300m_full` | `facebook/wav2vec2-xls-r-300m` | всю модель, кроме свёрточного кодировщика (300M) | 1e-4 |

Во всех трёх включены SpecAugment (маскирование по времени и по признакам) и dropout/layerdrop. У Казаковой
при обучении w2v-BERT 2.0 всё это было выключено. Литература (Liang, Levow 2025) говорит, что при объёме
меньше часа выигрывают адаптеры MMS, а примерно с часа полное дообучение их догоняет. После чистки наш трейн
составляет 1,3 ч (тест 15 мин, дев 6 мин), то есть мы как раз в зоне, где исход заранее не очевиден.

**Данные.** Датасет `even_asr_dataset` собирается скриптом `prepare_even_asr_dataset.py`:
транскрипция переводится в поверхностную запись латиницей лаборатории (без дефисов, ∅, вариантов),
каждый клип заново выравнивается MMS_FA и обрезается по первому и последнему слову, дубли eaf/docx
убираются. Деление на train/dev/test идёт **по консультантам**: в тест и дев попадают только записи,
где все консультанты отложены (`split_speakers.json`).

**Метрики.** Главная CER, вторая WER. Считаем их в двух вариантах:
* `lab`: строгая латиница лаборатории;
* `red`: упрощённый алфавит (ə→e, ɵ→o, ɣ→g, ǯ/ž→d, без апострофов), чтобы сравнивать с бейзлайнами
  Казаковой, которые пишут кириллицей (ноутбук `even_asr_baseline_eval`).

Для теста дополнительно считаем отдельно повторяющиеся стимулы (тот же текст или перевод есть в трейне)
и новые, а также CER по каждому консультанту.

**Как запустить на Kaggle**
1. *Add Input* → свой датасет с `even_asr_dataset.zip` (Kaggle распакует сам).
2. *Settings* → Accelerator: **GPU T4 x2** (используется одна) или P100; *Internet*: **On** (модели качаются с HF).
3. В ячейке конфигурации выбрать эксперименты в `RUN`. Грубая оценка на T4 (не замеряли): MMS-1B около 1 ч,
   w2v-BERT 2.0 около 1–1,5 ч, XLS-R 300M около 45 мин. Все три должны влезть в одну 12-часовую сессию,
   но их можно запускать и по одному: результаты дописываются в `/kaggle/working/results.csv`.
4. *Save Version* → *Save & Run All (Commit)*, чтобы обучение шло без открытой вкладки.
'''))
ft.append(code(r'''
!pip install -q jiwer
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # меньше фрагментации памяти GPU
import torch, transformers, sys
print("torch", torch.__version__, "| transformers", transformers.__version__, "| python", sys.version.split()[0])
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нет")
'''))
ft.append(code(FIND_DATA))
ft.append(md("## Конфигурация"))
ft.append(code(r'''
RUN = ["mms1b_adapter", "w2vbert2_full", "xlsr300m_full"]   # какие эксперименты запускать в этой сессии

# Общая регуляризация. SpecAugment в HF: mask_time_prob примерно равна доле замаскированных кадров.
SPEC_FULL = dict(mask_time_prob=0.25, mask_time_length=10, mask_time_min_masks=2,
                 mask_feature_prob=0.1, mask_feature_length=64)
DROP_FULL = dict(hidden_dropout=0.1, activation_dropout=0.1, attention_dropout=0.1,
                 feat_proj_dropout=0.1, final_dropout=0.1, layerdrop=0.05)

EXPERIMENTS = {
    "mms1b_adapter": dict(
        family="w2v", checkpoint="facebook/mms-1b-all", mode="adapter",
        lr=1e-3, max_steps=2500, warmup_steps=200, batch_seconds=60,
        spec=dict(mask_time_prob=0.1, mask_time_length=10, mask_time_min_masks=2,
                  mask_feature_prob=0.05, mask_feature_length=64),
        dropout=dict(hidden_dropout=0.1, activation_dropout=0.05, attention_dropout=0.1,
                     feat_proj_dropout=0.05, final_dropout=0.1, layerdrop=0.05),
        grad_ckpt=True),   # адаптеры стоят во всех 48 слоях: без checkpointing не влезает в T4
    "w2vbert2_full": dict(
        family="w2vbert", checkpoint="facebook/w2v-bert-2.0", mode="full",
        lr=5e-5, max_steps=3000, warmup_steps=300, batch_seconds=60,
        spec=SPEC_FULL, dropout=DROP_FULL, grad_ckpt=True),
    "xlsr300m_full": dict(
        family="w2v", checkpoint="facebook/wav2vec2-xls-r-300m", mode="full",
        lr=1e-4, max_steps=4000, warmup_steps=400, batch_seconds=80,
        spec=SPEC_FULL, dropout=DROP_FULL, grad_ckpt=True),
}

COMMON = dict(
    seed=42,
    weight_decay=0.0,
    grad_clip=1.0,
    eval_every=200,          # шагов оптимизатора между оценками на деве
    patience=6,              # ранняя остановка: столько оценок подряд без улучшения CER на деве
    min_dur=0.4, max_dur=15.0,
    num_workers=0,            # аудио уже в памяти, отдельные процессы не нужны
    eval_batch_seconds=40,    # секунд аудио в батче при распознавании дева/теста
    max_oom_skips=20,         # сколько батчей можно пропустить из-за нехватки памяти, дальше ошибка
    save_full_model=False,   # True: сохранить лучшую полную модель (1–4 ГБ) в /kaggle/working
    eval_hse=True,           # дополнительно прогнать even_speech_hse (кириллица -> латиница, метрика red)
)
'''))
ft.append(md("## Данные и словарь"))
ft.append(code(r'''
import json, random, unicodedata, numpy as np, pandas as pd, soundfile as sf

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(COMMON["seed"])

meta = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"))
meta["text"] = meta["text"].map(lambda t: unicodedata.normalize("NFC", str(t)))
print(meta.groupby("split").agg(clips=("uid", "size"), hours=("duration", lambda x: round(x.sum() / 3600, 2)),
                                consultants=("consultants", "nunique")))
print(json.load(open(os.path.join(DATA_DIR, "split_speakers.json"))))

train_df = meta[(meta.split == "train") & meta.duration.between(COMMON["min_dur"], COMMON["max_dur"])].reset_index(drop=True)
dev_df = meta[meta.split == "dev"].reset_index(drop=True)
test_df = meta[meta.split == "test"].reset_index(drop=True)
print(f"train {len(train_df)} | dev {len(dev_df)} | test {len(test_df)}")

AUDIO = {}
def load(uid_path):
    if uid_path not in AUDIO:
        w, sr = sf.read(os.path.join(DATA_DIR, uid_path), dtype="float32")
        assert sr == 16000
        AUDIO[uid_path] = w
    return AUDIO[uid_path]
for p in meta.path: load(p)
print("аудио в памяти:", round(sum(a.nbytes for a in AUDIO.values()) / 1e9, 2), "ГБ")
'''))
ft.append(code(TEXT_UTILS))
ft.append(code(r'''
from transformers import Wav2Vec2CTCTokenizer

chars = sorted(set("".join(train_df.text)))
vocab = {c: i for i, c in enumerate(c for c in chars if c != " ")}
vocab["|"] = len(vocab); vocab["[UNK]"] = len(vocab); vocab["[PAD]"] = len(vocab)
VOCAB_DIR = os.path.join(OUT_DIR, "vocab"); os.makedirs(VOCAB_DIR, exist_ok=True)
json.dump(vocab, open(os.path.join(VOCAB_DIR, "vocab.json"), "w"), ensure_ascii=False)
tokenizer = Wav2Vec2CTCTokenizer(os.path.join(VOCAB_DIR, "vocab.json"), unk_token="[UNK]", pad_token="[PAD]",
                                 word_delimiter_token="|", do_lower_case=False)
print(len(vocab), "символов:", "".join(chars))
unseen = set("".join(pd.concat([dev_df.text, test_df.text]))) - set(chars)
print("символы дева/теста, которых нет в трейне:", unseen or "нет")
# group_tokens=False: обычный decode склеивает повторы (как при CTC-декодировании), и "illatan" дал бы "ilatan"
bad = [t for t in train_df.text if tokenizer.decode(tokenizer(t).input_ids, group_tokens=False) != t]
assert not bad, bad[:5]
'''))
ft.append(md(r'''
## Батчи

Батч собирается по суммарной длительности аудио (`batch_seconds`), клипы похожей длины идут вместе:
так меньше паддинга и память GPU не скачет.
'''))
ft.append(code(r'''
from torch.utils.data import DataLoader, Sampler
from transformers import Wav2Vec2FeatureExtractor, SeamlessM4TFeatureExtractor

def make_fe(family, checkpoint):
    if family == "w2vbert":
        return SeamlessM4TFeatureExtractor.from_pretrained(checkpoint)
    return Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0,
                                    do_normalize=True, return_attention_mask=True)

class SecondsBatchSampler(Sampler):
    def __init__(self, durations, max_seconds, shuffle, seed=0):
        self.d, self.max_s, self.shuffle, self.seed, self.epoch = np.asarray(durations), max_seconds, shuffle, seed, 0
    def _batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = np.arange(len(self.d))
        if self.shuffle:   # перемешиваем, потом сортируем внутри крупных кусков
            idx = rng.permutation(idx)
            chunks = [idx[i:i + 400] for i in range(0, len(idx), 400)]
            idx = np.concatenate([c[np.argsort(self.d[c])] for c in chunks])
        else:
            idx = idx[np.argsort(self.d[idx])]
        batches, cur, cur_max = [], [], 0.0
        for i in idx:
            m = max(cur_max, self.d[i])
            if cur and m * (len(cur) + 1) > self.max_s:
                batches.append(cur); cur, m = [], self.d[i]
            cur.append(int(i)); cur_max = m
        if cur: batches.append(cur)
        if self.shuffle: rng.shuffle(batches)
        return batches
    def __iter__(self):
        b = self._batches(); self.epoch += 1
        return iter(b)
    def __len__(self):
        return len(self._batches())

class Collator:
    def __init__(self, fe, family, with_labels=True):
        self.fe, self.family, self.with_labels = fe, family, with_labels
    def __call__(self, rows):
        wavs = [load(r["path"]) for r in rows]
        feats = self.fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
        batch = dict(feats)
        if self.with_labels:
            lab = tokenizer([r["text"] for r in rows], padding=True, return_tensors="pt")
            batch["labels"] = lab.input_ids.masked_fill(lab.attention_mask.ne(1), -100)
        return batch

def loader(df, fe, family, max_seconds, shuffle, with_labels=True):
    rows = df.to_dict("records")
    return DataLoader(rows, batch_sampler=SecondsBatchSampler(df.duration.values, max_seconds, shuffle, COMMON["seed"]),
                      collate_fn=Collator(fe, family, with_labels), num_workers=COMMON["num_workers"])
'''))
ft.append(md(r'''
## Модели

* **MMS-1B с адаптерами** (рецепт из блога HF про MMS): `init_adapter_layers()` создаёт новые
  адаптеры в каждом слое трансформера, `freeze_base_model()` замораживает всё остальное. Обучаются
  адаптеры и новый выходной слой под наш алфавит.
* **w2v-BERT 2.0** целиком, с `add_adapter=True` (свёрточный адаптер поверх энкодера, как у Казаковой
  и в блоге HF) и gradient checkpointing.
* **XLS-R 300M** целиком, свёрточный кодировщик признаков заморожен (стандартный рецепт).
'''))
ft.append(code(r'''
from transformers import Wav2Vec2ForCTC, Wav2Vec2BertForCTC

def build_model(cfg):
    kw = dict(vocab_size=len(tokenizer), pad_token_id=tokenizer.pad_token_id, ctc_loss_reduction="mean",
              ctc_zero_infinity=True, ignore_mismatched_sizes=True, **cfg["spec"], **cfg["dropout"])
    if cfg["family"] == "w2vbert":
        model = Wav2Vec2BertForCTC.from_pretrained(cfg["checkpoint"], add_adapter=True, **kw)
    else:
        model = Wav2Vec2ForCTC.from_pretrained(cfg["checkpoint"], **kw)
    if cfg["mode"] == "adapter":
        model.init_adapter_layers()
        model.freeze_base_model()
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter_layer" in n) or n.startswith("lm_head")
    elif cfg["family"] == "w2v":
        model.freeze_feature_encoder()
    if cfg.get("grad_ckpt"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"обучаемых параметров: {n_tr / 1e6:.1f}M из {n_all / 1e6:.0f}M")
    return model
'''))
ft.append(md("## Обучение и оценка"))
ft.append(code(r'''
import time, math, copy, gc

DEVICE = "cuda"

@torch.no_grad()
def transcribe(model, df, fe, family, max_seconds=None):
    """Жадное CTC-декодирование. Если батч не влез в память, распознаём его клипы по одному."""
    model.eval()
    torch.cuda.empty_cache()
    max_seconds = max_seconds or COMMON["eval_batch_seconds"]
    rows = df.to_dict("records")
    collate = Collator(fe, family, with_labels=False)

    def run(batch_rows):
        batch = {k: v.to(DEVICE) for k, v in collate(batch_rows).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**batch).logits
        return tokenizer.batch_decode(logits.argmax(-1).cpu().numpy())

    out = [""] * len(df)
    for idx in SecondsBatchSampler(df.duration.values, max_seconds, shuffle=False):
        hyps = None
        try:
            hyps = run([rows[i] for i in idx])
        except torch.cuda.OutOfMemoryError:
            pass
        if hyps is None:
            torch.cuda.empty_cache()
            hyps = [run([rows[i]])[0] for i in idx]
        for i, h in zip(idx, hyps):
            out[i] = h
    torch.cuda.empty_cache()
    return out

def evaluate(df, hyps):
    refs = [clean_lab(t) for t in df.text]
    hyps_c = [clean_lab(h) for h in hyps]
    lab = scores(refs, hyps_c)
    red = scores([reduce_lab(r) for r in refs], [reduce_lab(h) for h in hyps_c])
    return {"CER_lab": lab["CER"], "WER_lab": lab["WER"], "CER_red": red["CER"], "WER_red": red["WER"], "n": lab["n"]}

def train(name, cfg):
    set_seed(COMMON["seed"])
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    fe = make_fe(cfg["family"], cfg["checkpoint"])
    model = build_model(cfg).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=COMMON["weight_decay"])
    W, T = cfg["warmup_steps"], cfg["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / W, max(0.0, (T - s) / max(1, T - W))))
    scaler = torch.amp.GradScaler("cuda")
    dl = loader(train_df, fe, cfg["family"], cfg["batch_seconds"], shuffle=True)
    print(f"[{name}] батчей в эпохе: {len(dl)}, шагов: {T} (~{T / len(dl):.1f} эпох)")

    hist, best, best_state, bad, step, t0 = [], 1e9, None, 0, 0, time.time()
    run_loss, run_n, skipped, oom = 0.0, 0, 0, 0
    while step < T and bad < COMMON["patience"]:
        for batch in dl:
            model.train()
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            hit_oom = False
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    skipped += 1; opt.zero_grad(set_to_none=True); continue
                scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError:
                hit_oom = True
            if hit_oom:   # чистим уже вне except: traceback держит ссылки на тензоры батча
                oom += 1
                batch = loss = None
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                print(f"  OOM на шаге {step}, батч пропущен ({oom})", flush=True)
                if oom > COMMON["max_oom_skips"]:
                    raise RuntimeError("слишком много OOM: уменьшите batch_seconds в EXPERIMENTS")
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, COMMON["grad_clip"])
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1; run_loss += loss.item(); run_n += 1
            if step % COMMON["eval_every"] == 0 or step == T:
                m = evaluate(dev_df, transcribe(model, dev_df, fe, cfg["family"]))
                rec = dict(step=step, train_loss=round(run_loss / run_n, 4), lr=sched.get_last_lr()[0],
                           minutes=round((time.time() - t0) / 60, 1), **{f"dev_{k}": v for k, v in m.items()})
                hist.append(rec); run_loss, run_n = 0.0, 0
                improved = m["CER_lab"] < best
                if improved:
                    best, bad = m["CER_lab"], 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                                  if cfg["mode"] != "adapter" or "adapter_layer" in k or k.startswith("lm_head")}
                else:
                    bad += 1
                print(rec, "*" if improved else "", flush=True)
            if step >= T or bad >= COMMON["patience"]:
                break
    if skipped: print("пропущено батчей с inf/nan loss:", skipped)
    if oom: print("пропущено батчей из-за нехватки памяти:", oom)
    print(f"пик памяти GPU: {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
    model.load_state_dict(best_state, strict=False)
    pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, f"{name}_history.csv"), index=False)
    return model, fe, hist
'''))
ft.append(code(r'''
def detailed_report(name, df, hyps):
    d = df[["uid", "consultants", "seen_text", "seen_translation", "duration", "text"]].copy()
    d["hyp"] = [clean_lab(h) for h in hyps]
    d["ref"] = [clean_lab(t) for t in d.text]
    d.drop(columns="text").to_csv(os.path.join(OUT_DIR, f"{name}_test_predictions.csv"), index=False)
    rows = [{"part": "all", **evaluate(df, hyps)}]
    seen = (df.seen_text | df.seen_translation).values
    for flag, lab in [(True, "repeated_stimulus"), (False, "new_stimulus")]:
        m = seen == flag
        if m.any():
            rows.append({"part": lab, **evaluate(df[m], [h for h, k in zip(hyps, m) if k])})
    for spk, g in df.groupby("consultants"):
        rows.append({"part": f"spk:{spk}", **evaluate(g, [hyps[i] for i in g.index])})
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(OUT_DIR, f"{name}_test_report.csv"), index=False)
    return rep

HSE = None
def load_hse():
    """even_speech_hse (Казакова): 129 фрагментов, кириллица. Внешний полевой тест, говорящие могут пересекаться."""
    global HSE
    if HSE is not None: return HSE
    from huggingface_hub import snapshot_download
    import librosa
    d = snapshot_download("tbkazakova/even_speech_hse", repo_type="dataset")
    h = pd.read_csv(os.path.join(d, "metadata.csv"))
    h["path"] = [os.path.join(d, f) for f in h.file_name]
    for p in h.path:
        w, sr = sf.read(p, dtype="float32", always_2d=True); w = w.mean(1)
        if sr != 16000: w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        AUDIO[p] = w
    h["duration"] = [len(AUDIO[p]) / 16000 for p in h.path]
    h["text"] = [cyr2lab(clean_cyr(t)) for t in h.transcription]
    HSE = h.reset_index(drop=True)
    return HSE
'''))
ft.append(md("## Запуск экспериментов"))
ft.append(code(r'''
RES_PATH = os.path.join(OUT_DIR, "results.csv")
results = pd.read_csv(RES_PATH).to_dict("records") if os.path.exists(RES_PATH) else []

for name in RUN:
    cfg = EXPERIMENTS[name]
    print("=" * 30, name, "=" * 30)
    t0 = time.time()
    model, fe, hist = train(name, cfg)
    dev_hyps = transcribe(model, dev_df, fe, cfg["family"])
    test_hyps = transcribe(model, test_df, fe, cfg["family"])
    rep = detailed_report(name, test_df, test_hyps)
    print(rep.to_string(index=False))
    for i in range(min(8, len(test_df))):
        print(f"  REF: {clean_lab(test_df.text[i])}\n  HYP: {clean_lab(test_hyps[i])}")
    row = {"experiment": name, "checkpoint": cfg["checkpoint"], "mode": cfg["mode"],
           "best_step": min(hist, key=lambda r: r["dev_CER_lab"])["step"], "minutes": round((time.time() - t0) / 60, 1),
           **{f"dev_{k}": v for k, v in evaluate(dev_df, dev_hyps).items()},
           **{f"test_{k}": v for k, v in rep.iloc[0].drop("part").items()}}
    for part in ["repeated_stimulus", "new_stimulus"]:
        r = rep[rep.part == part]
        if len(r): row[f"test_CER_lab_{part}"] = r.CER_lab.iloc[0]
    if COMMON["eval_hse"]:
        try:
            h = load_hse()
            m = evaluate(h, transcribe(model, h, fe, cfg["family"]))
            row.update({"hse_CER_red": m["CER_red"], "hse_WER_red": m["WER_red"]})
        except Exception as ex:
            print("even_speech_hse пропущен:", ex)
    results = [r for r in results if r["experiment"] != name] + [row]
    pd.DataFrame(results).to_csv(RES_PATH, index=False)

    out = os.path.join(OUT_DIR, f"model_{name}"); os.makedirs(out, exist_ok=True)
    tokenizer.save_pretrained(out); fe.save_pretrained(out)
    if cfg["mode"] == "adapter":   # только адаптеры и выходной слой, ~10 МБ
        torch.save({k: v.cpu() for k, v in model.state_dict().items() if "adapter_layer" in k or k.startswith("lm_head")},
                   os.path.join(out, "adapter_and_head.pt"))
        model.config.save_pretrained(out)
    elif COMMON["save_full_model"]:
        model.half().save_pretrained(out)
    else:
        model.config.save_pretrained(out)
    del model; gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(results)
'''))
ft.append(md("## Сводка"))
ft.append(code(r'''
import matplotlib.pyplot as plt

res = pd.read_csv(RES_PATH)
cols = [c for c in ["experiment", "best_step", "minutes", "dev_CER_lab", "test_CER_lab", "test_WER_lab",
                    "test_CER_red", "test_WER_red", "test_CER_lab_repeated_stimulus", "test_CER_lab_new_stimulus",
                    "hse_CER_red", "hse_WER_red"] if c in res.columns]
display(res[cols])

fig, ax = plt.subplots(figsize=(7, 4))
for name in res.experiment:
    p = os.path.join(OUT_DIR, f"{name}_history.csv")
    if os.path.exists(p):
        h = pd.read_csv(p); ax.plot(h.step, h.dev_CER_lab, marker="o", ms=3, label=name)
ax.set_xlabel("шаг"); ax.set_ylabel("CER на деве, %"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "dev_cer_curves.png"), dpi=120); plt.show()
'''))
ft.append(md(r'''
### Что смотреть в результатах

* `results.csv`: одна строка на эксперимент (дев, тест, повторные и новые стимулы, even_speech_hse).
* `<эксперимент>_test_report.csv`: CER/WER на тесте целиком, по типу стимула и по каждому консультанту.
* `<эксперимент>_test_predictions.csv`: гипотезы для разбора ошибок.
* `<эксперимент>_history.csv` и `dev_cer_curves.png`: кривые на деве.

Тест маленький (8 консультантов, около 15 минут), поэтому разница в 1–2 п.п. CER между моделями
может быть шумом. Для надёжного вывода стоит повторить лучшие конфигурации с 2–3 сидами
(`COMMON["seed"]`) или поменять, кто из консультантов в тесте (`prepare_even_asr_dataset.py --test ...`).
'''))
save(ft, "even_asr_finetune.ipynb")

# ---------------------------------------------------------------------------
# notebook 2: baseline evaluation
# ---------------------------------------------------------------------------
bl = []
bl.append(md(r'''
# Эвенский ASR: оценка бейзлайнов на нашем тесте

Прогоняем без дообучения модели Т. Казаковой (ВКР 2024, https://github.com/tbkazakova/even_asr):

| Модель | Данные обучения | CER на своём тесте |
|---|---|---|
| `tbkazakova/wav2vec-bert-2.0-even-pakendorf` (основной бейзлайн) | Пакендорф | 21–22% |
| `tbkazakova/wav2vec2-large-mms-1b-even-pakendorf` | Пакендорф | 27–28% |
| `tbkazakova/wav2vec2-large-mms-1b-even-biblical` | Библия | 11–15% |

Наших записей эти модели не видели, поэтому оценивать их можно не только на тесте, но и на всём датасете
(train + dev + test): так оценка стабильнее. Числа на тесте нужны для прямого сравнения с ноутбуком
`even_asr_finetune`.

**Проверка конвейера.** Сначала прогоняем модели на `even_speech_hse` (129 фрагментов, кириллица)
и сравниваем с пересчётом по предсказаниям из репозитория: CER 29,6% (w2v-BERT, Пакендорф), 28,6% (MMS,
Пакендорф), 43,4% (MMS, Библия). Для обеих MMS наш прогон совпадает до десятых (28,57% и 43,41%).
w2v-BERT у нас даёт 25,5%, то есть лучше, чем по сохранённым предсказаниям. Причину мы не нашли:
баг из карточки модели (`librosa.load` на 22 кГц без ресемплинга) дал бы не 29,6%, а 55%.

**Кириллица → латиница.** Модели пишут эвенской кириллицей, наши референсы записаны латиницей лаборатории.
Переводим выход моделей в латиницу правилами (`cyr2lab`): ӈ→ŋ, ы→ɨ, ч→č, ш→š, в→w, дж→ǯ, ө/ӫ→ɵ;
е/ё/ю/я дают je/jo/ju/ja в начале слова и после гласной, d'/l'/n'/t' + гласную после д/л/н/т.
Перевод приблизительный: кириллица не различает e и ə, не всегда передаёт палатальность и т. п. Поэтому
считаем две метрики:
* `lab`: строгое сравнение в латинице лаборатории (занижает качество бейзлайна);
* `red`: упрощённый алфавит с обеих сторон (ə/ɛ→e, ɵ→o, ɣ→g, ǯ/ž→d, q→k, без апострофов).
  Для сравнения с нашими моделями берём её.

**Как запустить на Kaggle:** добавить датасет `even_asr_dataset` через *Add Input*, включить GPU (T4/P100)
и Internet. Время работы около 20–30 минут.
'''))
bl.append(code(r'''
!pip install -q jiwer
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нет")
'''))
bl.append(code(FIND_DATA))
bl.append(code(TEXT_UTILS))
bl.append(code(r'''
import json, numpy as np, pandas as pd, soundfile as sf, librosa, time, gc

BASELINES = {
    "kazakova_w2vbert2_pakendorf": dict(repo="tbkazakova/wav2vec-bert-2.0-even-pakendorf", kind="w2vbert"),
    "kazakova_mms1b_pakendorf": dict(repo="tbkazakova/wav2vec2-large-mms-1b-even-pakendorf", kind="mms"),
    "kazakova_mms1b_biblical": dict(repo="tbkazakova/wav2vec2-large-mms-1b-even-biblical", kind="mms"),
}
RUN = list(BASELINES)
EVAL_ALL_SPLITS = True       # кроме теста, оценить на всём нашем датасете
BATCH_SECONDS = 60           # секунд аудио в батче при распознавании (меньше, если не хватает памяти GPU)
REF_HSE = {"kazakova_w2vbert2_pakendorf": 29.6, "kazakova_mms1b_pakendorf": 28.6, "kazakova_mms1b_biblical": 43.4}

meta = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"))
AUDIO = {}
def load(path):
    if path not in AUDIO:
        w, sr = sf.read(path, dtype="float32", always_2d=True); w = w.mean(1)
        if sr != 16000: w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        AUDIO[path] = w
    return AUDIO[path]
meta["abs_path"] = [os.path.join(DATA_DIR, p) for p in meta.path]
for p in meta.abs_path: load(p)
print(meta.groupby("split").agg(clips=("uid", "size"), hours=("duration", lambda x: round(x.sum() / 3600, 2))))

from huggingface_hub import snapshot_download
hse_dir = snapshot_download("tbkazakova/even_speech_hse", repo_type="dataset")
hse = pd.read_csv(os.path.join(hse_dir, "metadata.csv"))
hse["abs_path"] = [os.path.join(hse_dir, f) for f in hse.file_name]
for p in hse.abs_path: load(p)
hse["duration"] = [len(AUDIO[p]) / 16000 for p in hse.abs_path]
print("even_speech_hse:", len(hse), "фрагментов,", round(hse.duration.sum() / 60, 1), "мин")
'''))
bl.append(code(r'''
from transformers import AutoModelForCTC, AutoProcessor, Wav2Vec2ForCTC, Wav2Vec2BertProcessor

DEVICE = "cuda"

def load_baseline(cfg):
    if cfg["kind"] == "w2vbert":
        proc = Wav2Vec2BertProcessor.from_pretrained(cfg["repo"])
        model = AutoModelForCTC.from_pretrained(cfg["repo"])
    else:
        proc = AutoProcessor.from_pretrained(cfg["repo"])
        try:
            proc.tokenizer.set_target_lang("eve")
        except Exception as ex:
            print("set_target_lang:", ex)
        try:
            model = Wav2Vec2ForCTC.from_pretrained(cfg["repo"], target_lang="eve", ignore_mismatched_sizes=True)
        except Exception as ex:
            print("target_lang не сработал, грузим как есть:", ex)
            model = Wav2Vec2ForCTC.from_pretrained(cfg["repo"])
    assert model.config.vocab_size == len(proc.tokenizer), (model.config.vocab_size, len(proc.tokenizer))
    return proc, model.to(DEVICE).eval()

@torch.no_grad()
def transcribe(proc, model, paths, max_seconds=None):
    max_seconds = max_seconds or BATCH_SECONDS
    durs = np.array([len(AUDIO[p]) / 16000 for p in paths])
    order = np.argsort(durs)
    out, batch, cur = {}, [], 0.0
    def flush(batch):
        wavs = [AUDIO[paths[i]] for i in batch]
        inp = proc(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = {k: v.to(DEVICE) for k, v in inp.items() if k in ("input_values", "input_features", "attention_mask")}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**inp).logits
        for i, t in zip(batch, proc.batch_decode(logits.argmax(-1).cpu().numpy())):
            out[i] = t
    for i in order:
        if batch and durs[i] * (len(batch) + 1) > max_seconds:
            flush(batch); batch = []
        batch.append(i)
    if batch: flush(batch)
    return [out[i] for i in range(len(paths))]

def lab_metrics(refs_lab, hyps_cyr):
    hyps = [cyr2lab(clean_cyr(h)) for h in hyps_cyr]
    refs = [clean_lab(r) for r in refs_lab]
    a = scores(refs, hyps)
    b = scores([reduce_lab(r) for r in refs], [reduce_lab(h) for h in hyps])
    return {"CER_lab": a["CER"], "WER_lab": a["WER"], "CER_red": b["CER"], "WER_red": b["WER"], "n": a["n"]}, hyps
'''))
bl.append(md("## Прогон"))
bl.append(code(r'''
rows, reports = [], []
for name in RUN:
    cfg = BASELINES[name]; t0 = time.time()
    proc, model = load_baseline(cfg)

    # 1) проверка на even_speech_hse: сравнение в кириллице, как в обзоре
    h_hyp = transcribe(proc, model, list(hse.abs_path))
    hse_cyr = scores([clean_cyr(t) for t in hse.transcription], [clean_cyr(t) for t in h_hyp])
    hse_red = scores([reduce_lab(cyr2lab(clean_cyr(t))) for t in hse.transcription],
                     [reduce_lab(cyr2lab(clean_cyr(t))) for t in h_hyp])
    print(f"[{name}] even_speech_hse CER {hse_cyr['CER']}% (в репозитории {REF_HSE[name]}%), WER {hse_cyr['WER']}%")

    # 2) наш датасет
    hyps_cyr = transcribe(proc, model, list(meta.abs_path))
    pred = meta[["uid", "split", "consultants", "seen_text", "seen_translation", "duration", "text"]].copy()
    pred["hyp_cyr"] = hyps_cyr
    pred["hyp_lab"] = [cyr2lab(clean_cyr(h)) for h in hyps_cyr]
    pred.to_csv(os.path.join(OUT_DIR, f"{name}_predictions.csv"), index=False)

    row = {"model": name, "hse_CER_cyr": hse_cyr["CER"], "hse_WER_cyr": hse_cyr["WER"],
           "hse_CER_red": hse_red["CER"], "hse_WER_red": hse_red["WER"]}
    parts = {"test": pred.split == "test", "dev": pred.split == "dev"}
    if EVAL_ALL_SPLITS:
        parts["all"] = pred.split.notna()
    for part, m in parts.items():
        met, _ = lab_metrics(pred.text[m].tolist(), pred.hyp_cyr[m].tolist())
        row.update({f"{part}_{k}": v for k, v in met.items()})
    # по консультантам на всём датасете: модели их не видели
    for spk, g in pred.groupby("consultants"):
        met, _ = lab_metrics(g.text.tolist(), g.hyp_cyr.tolist())
        reports.append({"model": name, "consultants": spk, "split": g.split.iloc[0], **met})
    row["minutes"] = round((time.time() - t0) / 60, 1)
    rows.append(row); print(row)
    for i in pred[pred.split == "test"].index[:6]:
        print(f"  REF: {clean_lab(pred.text[i])}\n  HYP: {pred.hyp_lab[i]}   ({clean_cyr(pred.hyp_cyr[i])})")
    del model; gc.collect(); torch.cuda.empty_cache()

res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT_DIR, "baseline_results.csv"), index=False)
spk = pd.DataFrame(reports); spk.to_csv(os.path.join(OUT_DIR, "baseline_by_consultant.csv"), index=False)
res
'''))
bl.append(md("## Сводка"))
bl.append(code(r'''
cols = [c for c in ["model", "hse_CER_cyr", "hse_WER_cyr", "test_CER_lab", "test_CER_red", "test_WER_red",
                    "dev_CER_red", "all_CER_red", "all_WER_red", "all_n"] if c in res.columns]
display(res[cols])
display(spk.pivot_table(index="consultants", columns="model", values="CER_red").round(1))
'''))
bl.append(md(r'''
### Как читать

* `hse_CER_cyr` должен быть близок к 25,5 / 28,6 / 43,4% (так вышло в нашем прогоне). Сильное
  расхождение скорее говорит об ошибке в загрузке модели или аудио, чем о модели.
* `test_CER_red` сравниваем с `test_CER_red` из `even_asr_finetune` (тот же тест, та же метрика).
* `all_*` даёт более устойчивую оценку бейзлайна на всех наших консультантах.
* `test_CER_lab` для бейзлайнов завышен из-за потерь при переводе кириллицы в латиницу, по нему
  модели Казаковой с нашими лучше не сравнивать.
'''))
save(bl, "even_asr_baseline_eval.ipynb")
