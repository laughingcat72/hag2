# TeleInspect v4

Поиск коррозии, повреждений поверхности и посторонних предметов на фото телекоммуникационных конструкций. Четыре модели YOLO11 работают локально на CPU. Веса включены.

## Запуск

Python 3.12 x64, Windows PowerShell.

```powershell
git clone https://github.com/laughingcat72/hag2.git
cd hag2
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.cmd "D:\Фото"
```

Можно перетащить файл или папку на `run.cmd`. Без аргументов программа читает `input`. На Linux после установки зависимостей используйте `python predict.py /path/to/photos`.

В `results` сохраняются изображения с рамками, JSON с координатами, классом, уверенностью и критичностью, таблица детекций `summary.csv` и очередь проверки `review.csv`. Предупреждения о качестве фото не блокируют обработку.

## Результаты

96 тестовых снимков, 92 объекта. **mAP50 61,75%, mAP50–95 19,61%, macro-F1 детекции 58,19%, средний IoU верных рамок 68,03%.**

| Режим | Найдено | Лишние рамки | Precision | Recall |
|---|---:|---:|---:|---:|
| Обычный | 55 | 40 | 57,89% | 59,78% |
| `--precision` | 37 | 10 | 78,72% | 40,22% |
| `--recall` | 64 | 148 | 30,19% | 69,57% |

Критичность задаётся по классу и площади рамки. Экспертных оценок критичности в датасете нет. [Метрики и ошибки](reports/RESULTS.md) · [Разметка](annotations/README.md) · [Обучение](TRAINING.md)

## Проверка

Из корня проекта в окружении с установленными зависимостями. Первые две команды работают без фотографий.

```powershell
python -m unittest discover -v
python verify_metrics.py
python dataset.py "D:\CV_Dataset.zip"
python evaluate.py test --out runs/test
python verify_metrics.py --reports runs/test
python stress.py --split test --out runs/test
python uncertainty.py --reports runs/test --out runs/test/uncertainty.json
```

[Исходный датасет](https://drive.google.com/drive/folders/1M_Ku55RN1W59LX6F_2T9TrCy_vGD1TEi?usp=sharing) · [AGPL-3.0](LICENSE)
