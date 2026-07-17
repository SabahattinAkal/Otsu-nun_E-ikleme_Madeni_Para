# Otsu Coin Vision

[![CI](https://github.com/SabahattinAkal/otsu-coin-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/SabahattinAkal/otsu-coin-vision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Erasmus AI Rebuild Series — Original 2022, rebuilt 2026**

This repository is a ground-up 2026 rebuild of a thresholding exercise created during my high-school Erasmus program in 2022. The untouched original is preserved in the `archive/erasmus-2022` branch and the `erasmus-2022-original` tag.

Otsu Coin Vision is an explainable classical computer-vision pipeline for coin-like objects. It compares thresholding methods, cleans the Otsu mask, separates touching instances with optional watershed segmentation, measures geometry, counts objects, and exports every processing stage.

## Visual demo

<p align="center">
  <img src="assets/demo/tokens-input.png" alt="Seven plain tokens on a dark background" width="47%">
  <img src="assets/demo/detected-tokens.png" alt="Seven detected token contours" width="47%">
</p>

The committed demo detects **7 of 7 separated objects**. It selected an Otsu threshold of `82.0`; accepted contours had circularity between `0.8923` and `0.9021`.

```powershell
otsu-coin-vision assets\demo\tokens-input.png `
  --output output\portfolio-demo `
  --min-circularity 0.35
```

![Cleaned Otsu foreground mask](assets/demo/cleaned-otsu-mask.png)

The full machine-readable output is committed as [report.json](assets/demo/report.json).

> The token scene is an original AI-generated generic test fixture with no currency markings. Segmentation, contours, measurements, labels, and count are real outputs produced by this repository.

## Advanced: touching-object separation

A single external contour merges touching objects. Version 1.1 adds marker-based watershed segmentation with distance-transform seeds normalized independently inside each connected component. That detail preserves small isolated objects while still splitting a merged pair.

<p align="center">
  <img src="assets/demo/touching-contour-result.png" alt="Touching tokens merged into one contour" width="47%">
  <img src="assets/demo/touching-watershed-result.png" alt="Touching tokens split by watershed" width="47%">
</p>

| Method | Detected objects |
|---|---:|
| External contour | 1 |
| Watershed (`peak_ratio=0.70`) | **2** |

```powershell
otsu-coin-vision assets\demo\touching-tokens-input.png `
  --method watershed `
  --watershed-peak-ratio 0.70 `
  --min-circularity 0.25 `
  --output output\touching-watershed
```

The exact measurements are stored in [touching-watershed-report.json](assets/demo/touching-watershed-report.json). For labeled datasets, `binary_mask_metrics` reports IoU, precision, recall, and F1; `count_metrics` reports absolute count error and count accuracy.

## Why Otsu selected that threshold

Version 1.2 evaluates every candidate intensity from 0 to 255 and exports the
between-class variance objective that Otsu maximizes:

![Otsu threshold objective](assets/demo/threshold-analysis.svg)

The red line is the automatically selected threshold. This replaces the old
manual trackbar exercise with an explainable, reproducible analysis: the report
records the selected candidate, maximum objective value, and foreground
fraction, while the SVG shows the complete search landscape.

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

The output directory contains grayscale, blur, threshold, morphology, overlay,
montage, `threshold_analysis.svg`, and `report.json` artifacts. Sensitivity can
be tuned with `--min-area-ratio`, `--max-area-ratio`, and `--min-circularity`.

Run the interactive web demo:

```powershell
pip install -e ".[web]"
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`; OpenAPI documentation is at `/docs`.

## Pipeline

```text
Original → Grayscale → Gaussian blur → Otsu threshold
         → Morphological cleanup → Contours or watershed → Measurements + overlay
```

The border is treated as background, so both dark-on-light and light-on-dark scenes work. Contours are filtered by relative area and circularity instead of fixed pixel sizes, which makes the defaults less resolution-dependent.

Each accepted object includes center, enclosing radius, area, perimeter, circularity, and bounding box. Relative area limits make the same CLI useful across multiple resolutions; `--min-circularity` controls how strictly an object must resemble a circle.

## Project map

```text
src/otsu_coin_vision/
├── pipeline.py      # thresholds, morphology, contours/watershed, measurements
├── evaluation.py    # mask/count metrics and Otsu objective explanation
├── evaluation.py    # mask and count metrics
├── cli.py           # artifact/report generation
└── __main__.py      # python -m entry point
app/main.py          # FastAPI upload demo
tests/test_pipeline.py
assets/demo/         # input, mask, detection overlay, JSON report
```

## Docker and tests

```powershell
docker build -t otsu-coin-vision .
docker run --rm -p 8000:8000 otsu-coin-vision
python -m unittest discover -s tests -v
```

## Türkçe

Bu depo, 2022 yılında lise Erasmus programında hazırladığım Otsu eşikleme denemesinin 2026'da sıfırdan geliştirilmiş sürümüdür. Orijinal kod `archive/erasmus-2022` dalında ve `erasmus-2022-original` etiketinde değiştirilmeden korunur.

Yeni sürüm görüntüyü gri tona çevirir, gürültüyü azaltır, global/adaptive/Otsu eşiklerini karşılaştırır, Otsu maskesini morfolojik işlemlerle temizler ve ayrı duran para benzeri nesneleri konturlarla bulur. Her nesnenin adet, alan, çevre, yarıçap, bounding box ve dairesellik bilgisi JSON olarak raporlanır.

## Limitations

- Watershed can split moderately touching objects, but severe overlap, weak distance peaks, or irregular shapes can still require parameter tuning.
- This project counts segmented objects; it does not infer currency type or monetary value.
- Strong shadows, textured backgrounds, and extreme perspective can require parameter tuning or a learned model.

## Open-source use

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md). Do not treat the count as a monetary-value estimate or a safety-critical measurement.
