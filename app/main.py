"""FastAPI demo for the coin segmentation pipeline."""

from __future__ import annotations

import base64

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
import numpy as np

from otsu_coin_vision.pipeline import run_pipeline


app = FastAPI(title="Otsu Coin Vision", version="1.0.0")


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Otsu Coin Vision</title><style>body{font:16px system-ui;max-width:900px;margin:48px auto;padding:0 20px;background:#111827;color:#f8fafc}
.card{background:#1f2937;padding:24px;border-radius:18px}input,button{margin:8px;padding:10px}button{background:#14b8a6;color:#071a18;border:0;border-radius:9px;font-weight:700}
img{max-width:100%;margin-top:20px;border-radius:12px}</style></head><body><div class="card"><h1>Otsu Coin Vision</h1>
<p>Upload a coin-like object photograph to inspect segmentation, measurements, and count.</p><input id="file" type="file" accept="image/*">
<select id="method"><option value="contour">Contours</option><option value="watershed">Watershed</option></select><button onclick="run()">Analyze</button>
<h2 id="count"></h2><img id="overlay"><h3>Cleaned Otsu mask</h3><img id="mask"></div><script>
async function run(){const f=document.querySelector('#file').files[0];if(!f)return alert('Choose an image');const body=new FormData();body.append('file',f);
const method=document.querySelector('#method').value;const r=await fetch('/api/analyze?method='+method,{method:'POST',body});const d=await r.json();if(!r.ok)return alert(d.detail);document.querySelector('#count').textContent='Detected objects: '+d.coin_count+' ('+d.segmentation_method+')';
document.querySelector('#overlay').src='data:image/png;base64,'+d.overlay_base64;document.querySelector('#mask').src='data:image/png;base64,'+d.mask_base64;}</script></body></html>"""


def _encode(image: np.ndarray, *, rgb: bool) -> str:
    encoded_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if rgb else image
    ok, payload = cv2.imencode(".png", encoded_image)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode result")
    return base64.b64encode(payload).decode("ascii")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    method: str = Query("contour", pattern="^(contour|watershed)$"),
) -> dict[str, object]:
    payload = await file.read()
    if len(payload) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be smaller than 20 MB")
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Unsupported or invalid image")
    result = run_pipeline(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), method=method)
    return {
        "coin_count": result.coin_count,
        "segmentation_method": result.segmentation_method,
        "otsu_threshold": round(result.otsu_threshold, 4),
        "detections": [item.to_dict() for item in result.detections],
        "overlay_base64": _encode(result.overlay, rgb=True),
        "mask_base64": _encode(result.cleaned_mask, rgb=False),
    }
