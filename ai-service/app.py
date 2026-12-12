"""
안전 Safety Detector API
------------------------
factory_worker_monitor (FactoryWatch) frontend'i kutgan formatda javob beradi:
  POST /predict  (multipart/form-data, field: image)
  -> {"detections": [...], "summary": {...}, "events": [...]}

Ishga tushirish:
  uvicorn app:app --host 0.0.0.0 --port 8000
"""
import io
import os
from collections import deque

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = os.getenv("MODEL_PATH", "models/safety_detector.pt")
CONF = float(os.getenv("CONF", "0.4"))
ZONE = os.getenv("ZONE", "A구역")

# Frontend uchun nomlar (dataset sinfi -> API label)
LABEL_MAP = {
    "Person": "person",
    "Hardhat": "helmet",
    "NO-Hardhat": "no_helmet",
    "Safety Vest": "vest",
    "NO-Safety Vest": "no_vest",
    "Mask": "mask",
    "NO-Mask": "no_mask",
    "Safety Cone": "cone",
    "machinery": "machinery",
    "vehicle": "vehicle",
}

# Qaysi aniqlash qanday ogohlantirish beradi
ALERT_RULES = {
    "fire": ("화재 감지", "danger"),
    "no_helmet": ("안전모 미착용", "danger"),
    "no_vest": ("안전조끼 미착용", "warning"),
    "no_gloves": ("안전장갑 미착용", "warning"),
    "no_boots": ("안전화 미착용", "warning"),
    "no_goggle": ("보안경 미착용", "warning"),
}

FIRE_HISTORY = deque(maxlen=6)


def detect_fire(img: Image.Image):
    """Rang asosida alov: yorqin qizil-sariq hudud ketma-ket kadrlarda takrorlansa (taxminiy)."""
    rgb = np.asarray(img)
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 110, 190), (35, 255, 255))
    r, g, b = cv2.split(rgb)
    mask &= (((r > 190) & (r >= g) & (g > b)) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 0.004 * mask.size]
    FIRE_HISTORY.append(bool(regions))
    return regions if sum(FIRE_HISTORY) >= 4 else []

app = FastAPI(title="안전 Safety Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "classes": list(model.names.values())}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Rasm o'qilmadi")

    result = model.predict(img, conf=CONF, verbose=False)[0]
    W, H = img.size

    detections = []
    for box, cls, conf in zip(result.boxes.xyxy.tolist(),
                              result.boxes.cls.tolist(),
                              result.boxes.conf.tolist()):
        x1, y1, x2, y2 = box
        raw = model.names[int(cls)]
        detections.append({
            "label": LABEL_MAP.get(raw, raw),
            "confidence": round(conf, 3),
            # [x, y, width, height], 0–1 normalizatsiya
            "bbox": [round(x1 / W, 4), round(y1 / H, 4),
                     round((x2 - x1) / W, 4), round((y2 - y1) / H, 4)],
        })

    for x, y, w, h in detect_fire(img):
        detections.append({
            "label": "fire",
            "confidence": 1.0,
            "bbox": [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)],
        })

    labels = [d["label"] for d in detections]
    events = []
    for label, (title, severity) in ALERT_RULES.items():
        n = labels.count(label)
        if n:
            detail = ZONE if label == "fire" else f"{ZONE} · {n}명"
            events.append({"title": title, "detail": detail, "severity": severity})
    if labels.count("person") and not events:
        events.append({"title": "작업자 감지", "detail": ZONE, "severity": "info"})

    return {
        "detections": detections,
        "summary": {
            "workers": labels.count("person"),
            "helmets": labels.count("helmet"),
            "alerts": sum(1 for e in events if e["severity"] != "info"),
        },
        "events": events,
    }
