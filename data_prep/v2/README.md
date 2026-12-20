# Датасет v2: как собран

Скрипты по порядку. Нормализация текста та же, что в v1 (`surface()` из `../prepare_even_asr_dataset.py`).

1. `transcode.py`: все записи из годовых архивов в 16 кГц моно. FLAC нужен для нарезки, Opus для загрузки на Kaggle.
2. `parse_sources.py`: все расшифровки (Word-файлы сессий, «корпуса пар», EAF) в одну таблицу примеров с временем, если оно есть.
3. `examples.py`: нормализация текста, привязка примеров к записям, склейка дублей записей (WAV и MP3 одной сессии).
4. `emissions_job.py` и `make_kernels.py`: на Kaggle каждая запись целиком прогоняется через нашу модель (w2v-BERT 2.0) и MMS_FA, выходы сохраняются по кадрам.
5. `place.py` (поиск в `search.py`): место каждого примера в записи. Если время из расшифровки подходит к записи, ищем рядом с ним; если нет или времени нет, ищем по всей записи с учётом порядка примеров.
6. `refine.py`: точные границы и проверка выравниванием MMS_FA, как в v1.
7. `build.py`: фильтры, дубли, деление по консультантам, нарезка клипов. `card.py` пишет карточку датасета.

Проверки: `eval_place.py` прячет время у примеров, где оно есть, и смотрит, найдёт ли поиск то же место; `judge.py` распознаёт dev/test моделью Т. Казаковой, которая в отборе не участвовала.

```bash
python transcode.py <папка с архивами> work 10
python parse_sources.py <папка с данными> work/examples_raw.csv
python examples.py work/examples_raw.csv work/zip_listing.json work/examples.csv
python make_kernels.py work 1 0,1,2,3 a work/manifest.csv <kaggle-датасеты с аудио>   # затем kaggle kernels push
python place.py work/examples.csv work/em work/placed.csv
python refine.py work/located.csv work/audio16k work/refined.csv   # located.csv: placed.csv + text и transcription из examples.csv
python build.py work/examples.csv work/placed.csv work/refined.csv work/audio16k work/zip_listing.json even_asr_dataset_v2 \
    --test KEP,TJE,SAN,CNG,LMP,BTE,PJI,INE,MVV,BPM --dev SKE,XNN,CVS,APA,KMN,TMN,CMJ,CVV,MVM,KIE
python card.py even_asr_dataset_v2
```
