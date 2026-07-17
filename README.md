# Otsu Coin Vision

**Erasmus AI Rebuild Series — Original 2022, rebuilt 2026**

This repository is a ground-up 2026 rebuild of a thresholding exercise created during my high-school Erasmus program in 2022. The untouched original is preserved in the `archive/erasmus-2022` branch and the `erasmus-2022-original` tag.

Otsu Coin Vision is an explainable classical computer-vision pipeline for separated coin-like objects. It compares thresholding methods, cleans the Otsu mask, detects contours, measures geometry, counts objects, and exports every processing stage.

## 2022 → 2026

| Original exercise | Rebuilt project |
|---|---|
| Hard-coded missing `madeni_para.png` | Any common image format via CLI or upload |
| Otsu mask displayed in a desktop window | Eight reproducible image/report artifacts |
| No noise handling | Gaussian blur + morphological opening/closing |
| No detection or counting | Contours, circles, count and per-object measurements |
| No comparison | Global, adaptive and Otsu masks |
| One script, no tests | Package, web API, Docker, tests and CI |

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
otsu-coin-vision path\to\coins.jpg --output output
```

The output directory contains grayscale, blur, threshold, morphology, overlay, montage, and `report.json` artifacts. Sensitivity can be tuned with `--min-area-ratio`, `--max-area-ratio`, and `--min-circularity`.

Run the interactive web demo:

```powershell
pip install -e ".[web]"
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`; OpenAPI documentation is at `/docs`.

## Pipeline

```text
Original → Grayscale → Gaussian blur → Otsu threshold
         → Morphological cleanup → Contour filtering → Measurements + overlay
```

The border is treated as background, so both dark-on-light and light-on-dark scenes work. Contours are filtered by relative area and circularity instead of fixed pixel sizes, which makes the defaults less resolution-dependent.

## Docker and tests

```powershell
docker build -t otsu-coin-vision .
docker run --rm -p 8000:8000 otsu-coin-vision
python -m unittest discover -s tests -v
```

## Türkçe

Bu depo, 2022 yılında lise Erasmus programında hazırladığım Otsu eşikleme denemesinin 2026'da sıfırdan geliştirilmiş sürümüdür. Orijinal kod `archive/erasmus-2022` dalında ve `erasmus-2022-original` etiketinde değiştirilmeden korunur.

Yeni sürüm görüntüyü gri tona çevirir, gürültüyü azaltır, Otsu maskesini temizler, ayrı duran para benzeri nesneleri konturlarla bulur ve adet/alan/çevre/dairesellik ölçümlerini raporlar.

## Limitations

- Touching or heavily overlapping coins may merge into one contour; watershed is the next planned extension.
- This project counts segmented objects; it does not infer currency type or monetary value.
- Strong shadows, textured backgrounds, and extreme perspective can require parameter tuning or a learned model.
