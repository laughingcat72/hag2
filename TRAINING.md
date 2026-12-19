# Обучение TeleInspect v4

Python 3.12, PyTorch 2.7.1, Ultralytics 8.3.235. Команды для NVIDIA с CUDA 12.6 выполняются из корня проекта в активном окружении. Для CPU установите `requirements-train.txt` вместо `requirements-gpu.txt` и добавьте `--device cpu --workers 0` к четырём командам обучения.

```powershell
python -m pip install -r requirements-gpu.txt
python dataset.py "D:\CV_Dataset.zip"
python audit.py --out runs/audit.json
python train_large.py
python refine.py --init runs/large/weights/best.pt
python train_dense.py --init runs/large/weights/best.pt
python train_dense.py --nano
```

| Сеть | Примеры | Вход, px | Seed | Лучшая эпоха | Рамки коррозии | Повреждения | Предметы |
|---|---:|---:|---:|---:|---:|---:|---:|
| [YOLO11s](reports/training.csv) | 409 | 512 | 137 | 44 | 203 | 68 | 92 |
| [YOLO11s, редкие классы](reports/refinement.csv) | 489 | 448 | 247 | 4 | 209 | 116 | 140 |
| [YOLO11s, соседние очаги](reports/dense.csv) | 537 | 640 | 349 | 8 | 409 | 116 | 140 |
| [YOLO11n](reports/nano.csv) | 489 | 640 | 613 | 29 | 209 | 116 | 140 |

К 334 фото добавили 75 фрагментов, затем 80 повёрнутых вариантов редких классов. Для третьей сети добавили ещё 48 зеркальных композиций. Последние три столбца показывают число рамок по классам до случайных аугментаций. Во время обучения меняли яркость, цвет и масштаб, применяли сдвиги, отражения и Mosaic.

## Экспорт и подбор порогов

```powershell
python export_models.py runs/large/weights/best.pt --sizes 608 --out runs/models --prefix large
python export_models.py runs/refined/weights/best.pt --sizes 448 --out runs/models --prefix refined
python export_models.py runs/dense/weights/best.pt --sizes 640 --out runs/models --prefix dense
python export_models.py runs/nano/weights/best.pt --sizes 640 --out runs/models --prefix nano
python robust.py --base runs/models/large_608.onnx --fine runs/models/refined_448.onnx --dense runs/models/dense_640.onnx --nano runs/models/nano_640.onnx --out runs/v4
python evaluate.py test --model runs/v4/best.onnx --config runs/v4/inference.json --out runs/v4
python verify_metrics.py --reports runs/v4
```

Пути рассчитаны на первый запуск. Для проверки готовых весов после подготовки данных достаточно `python robust.py`. Для повторного экспорта без обучения используйте `weights/best.pt`, `weights/refined.pt`, `weights/dense.pt` и `weights/nano.pt`.

На val сравниваются [57 вариантов](reports/selection.json). Оригинал, поворот ±15° и яркость ×1,35 имеют веса 3, 1 и 1. Критерий выбора по каждому классу равен 0,35 × F1 + 0,30 × AP50 + 0,35 × AP50–95. Для F1 каждая группа исключается из подбора своего порога. Итоговые пороги выбраны по всей val с F1, F0,5 и F2 для обычного, строгого и чувствительного режимов.
