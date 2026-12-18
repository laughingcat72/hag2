"""Подсказки о качестве снимка без изменения входа или решения детектора."""

import numpy as np
from PIL import Image

WARNINGS = {
    "too_dark": "В тенях могут теряться детали, проверьте освещение объекта",
    "too_bright": "Возможна засветка, проверьте детали в светлых участках",
    "blur": "Мало резких деталей, проверьте фокус и при необходимости переснимите",
    "low_resolution": "Низкое разрешение, мелкие дефекты могут быть не видны",
}


def _detail_ratio(gray):
    """Отношение среднеквадратичных перепадов яркости на 1 и 4 пикселях."""

    def energy(step):
        x = gray[:, step:] - gray[:, :-step]
        y = gray[step:, :] - gray[:-step, :]
        return float(np.mean(x * x) + np.mean(y * y))

    # У плавного градиента отношение близко к 1/4. На резких краях оно выше.
    # Нижняя граница знаменателя защищает от деления на ноль на ровном фоне.
    return (energy(1) / max(energy(4), 1.0)) ** 0.5


def assess_quality(image):
    """Оценивает видимую детализацию всего кадра на масштабе до 640 px."""
    flags = []
    if min(image.size) < 128:
        flags.append("low_resolution")
    if max(image.size) > 640:
        scale = 640 / max(image.size)
        size = tuple(max(1, round(d * scale)) for d in image.size)
        image = image.resize(size, Image.Resampling.BILINEAR)
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mean = float(gray.mean())
    shadows = float((gray <= 5).mean())
    highlights = float((gray >= 250).mean())
    if mean < 50 or shadows > 0.35:
        flags.append("too_dark")
    if mean > 220 or highlights > 0.35:
        flags.append("too_bright")
    # Пропускаем оценку резкости при проблемах с экспозицией или размером кадра.
    ratio = None
    if not flags and min(image.size) >= 32:
        ratio = _detail_ratio(gray)
        if ratio < 0.285:
            flags.append("blur")
    return {
        "flags": flags,
        "warnings_ru": [WARNINGS[code] for code in flags],
        "mean_luma": round(mean, 2),
        "shadow_fraction": round(shadows, 5),
        "highlight_fraction": round(highlights, 5),
        "detail_ratio": None if ratio is None else round(ratio, 5),
    }
