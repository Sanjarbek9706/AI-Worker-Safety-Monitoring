"""
FactoryWatch — MacBook kamerasida real vaqtda xavfsizlik monitoringi.

Nimalarni aniqlaydi:
  1. Himoya vositasi yo'qligi (PPE modeli: no_helmet, no_vest, no_gloves, no_boots, no_goggle)
  2. Odam forklift yonida (xavfli yaqinlik)
  3. Alov / yong'in:
       - agar --fire-model berilsa, YOLO yong'in modeli bilan
       - aks holda rang + miltillash asosidagi oddiy detektor bilan (taxminiy)

Ishga tushirish:
  python safety_cam.py --model best.pt
  python safety_cam.py --model best.pt --fire-model fire.pt

Tugmalar:  q — chiqish,  s — skrinshot saqlash,  m — ovozni o'chirish/yoqish
"""

import argparse
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------- sozlamalar
VIOLATIONS = {
    "no_helmet": "KASKA YO'Q",
    "no_vest": "JILET YO'Q",
    "no_gloves": "QO'LQOP YO'Q",
    "no_boots": "XAVFSIZLIK OYOQ KIYIMI YO'Q",
    "no_goggle": "HIMOYA KO'ZOYNAGI YO'Q",
}
FIRE_LABELS = {"fire", "flame", "smoke"}

RED = (0, 0, 255)
ORANGE = (0, 140, 255)
GREEN = (0, 200, 0)
WHITE = (255, 255, 255)

SOUND_WARN = "/System/Library/Sounds/Sosumi.aiff"
SOUND_FIRE = "/System/Library/Sounds/Basso.aiff"


# ---------------------------------------------------------------- yordamchilar
def pick_device():
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def play_sound(path):
    """macOS'da afplay, boshqa tizimlarda terminal signali."""
    if sys.platform == "darwin" and Path(path).exists():
        subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("\a", end="", flush=True)


def boxes_near(a, b, margin=0.25):
    """a va b to'rtburchaklar (x1,y1,x2,y2) — b ni margin ulushiga kengaytirib kesishishni tekshiradi."""
    bw, bh = b[2] - b[0], b[3] - b[1]
    bx1, by1 = b[0] - bw * margin, b[1] - bh * margin
    bx2, by2 = b[2] + bw * margin, b[3] + bh * margin
    return not (a[2] < bx1 or a[0] > bx2 or a[3] < by1 or a[1] > by2)


class ColorFireDetector:
    """
    Model bo'lmaganda ishlatiladigan oddiy alov detektori.
    Yorqin sariq-qizil piksellar + ketma-ket kadrlarda takrorlanish + miltillash.
    Bu taxminiy usul: qizil-sariq yorug'lik yoki kiyim ham ba'zan signal berishi mumkin.
    """

    def __init__(self, min_area_ratio=0.004, window=10, need=6):
        self.min_area_ratio = min_area_ratio
        self.history = deque(maxlen=window)
        self.need = need
        self.prev_mask = None
        self.kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 110, 190), (35, 255, 255))
        b, g, r = cv2.split(frame)
        rgb_rule = ((r > 190) & (r >= g) & (g > b)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, rgb_rule)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=1)

        # Miltillash: alov shakli kadrdan kadrga o'zgaradi
        flicker = 0.0
        if self.prev_mask is not None:
            diff = cv2.bitwise_xor(mask, self.prev_mask)
            area = max(int(np.count_nonzero(mask)), 1)
            flicker = np.count_nonzero(diff) / area
        self.prev_mask = mask

        h, w = mask.shape
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > self.min_area_ratio * h * w]

        hit = bool(regions) and flicker > 0.15
        self.history.append(hit)
        confirmed = sum(self.history) >= self.need
        return confirmed, [(x, y, x + bw, y + bh) for x, y, bw, bh in regions]


def draw_label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def draw_alert_banner(img, lines, color, flash_on):
    h, w = img.shape[:2]
    if flash_on:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 14)
    bar_h = 40 + 32 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cv2.putText(img, "!!! OGOHLANTIRISH !!!", (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, WHITE, 2, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (20, 66 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)


# ---------------------------------------------------------------- asosiy sikl
def main():
    ap = argparse.ArgumentParser(description="FactoryWatch kamera testi")
    ap.add_argument("--model", default="best.pt", help="PPE modeli (Colab'dan yuklangan best.pt)")
    ap.add_argument("--fire-model", default=None, help="Ixtiyoriy: yong'in/tutun YOLO modeli (fire.pt)")
    ap.add_argument("--cam", type=int, default=0, help="Kamera raqami (MacBook ichki kamerasi = 0)")
    ap.add_argument("--conf", type=float, default=0.4, help="Ishonch chegarasi")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--cooldown", type=float, default=3.0, help="Ovozli signallar orasidagi soniya")
    args = ap.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"Model topilmadi: {args.model}  — Colab'dan best.pt ni shu papkaga yuklab oling.")

    device = pick_device()
    print(f"Qurilma: {device}")
    ppe_model = YOLO(args.model)
    fire_model = YOLO(args.fire_model) if args.fire_model else None
    color_fire = None if fire_model else ColorFireDetector()
    print("Yong'in aniqlash:", "YOLO modeli" if fire_model else "rang+miltillash (taxminiy)")

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.cam, backend)
    if not cap.isOpened():
        sys.exit("Kamera ochilmadi. System Settings > Privacy & Security > Camera bo'limida "
                 "Terminal (yoki VS Code) ga ruxsat bering.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    alerts_dir = Path("alerts")
    alerts_dir.mkdir(exist_ok=True)
    last_sound = 0.0
    last_snapshot = 0.0
    muted = False
    fps_t, fps = time.time(), 0.0
    names = ppe_model.names

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Kadr o'qilmadi, to'xtatildi.")
            break

        view = frame.copy()
        warn_lines, fire_lines = [], []

        # --- 1. PPE modeli
        res = ppe_model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0]
        persons, forklifts = [], []
        for box in res.boxes:
            cls = names[int(box.cls)]
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls in VIOLATIONS:
                color = RED
                warn_lines.append(VIOLATIONS[cls])
            elif cls == "forklift":
                color = ORANGE
                forklifts.append((x1, y1, x2, y2))
            else:
                color = GREEN
                if cls == "Person":
                    persons.append((x1, y1, x2, y2))
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            draw_label(view, f"{cls} {conf:.2f}", x1, max(y1, 20), color)

        # --- 2. Odam forklift yonida
        for p in persons:
            if any(boxes_near(p, f) for f in forklifts):
                warn_lines.append("ODAM FORKLIFT YONIDA - XAVFLI MASOFA")
                cv2.rectangle(view, p[:2], p[2:], RED, 4)
                break

        # --- 3. Yong'in
        if fire_model:
            fres = fire_model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0]
            for box in fres.boxes:
                label = fire_model.names[int(box.cls)].lower()
                if label in FIRE_LABELS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(view, (x1, y1), (x2, y2), RED, 3)
                    draw_label(view, f"{label.upper()} {float(box.conf):.2f}", x1, max(y1, 20), RED)
                    fire_lines.append("TUTUN ANIQLANDI" if label == "smoke" else "ALOV / YONG'IN ANIQLANDI")
        else:
            confirmed, regions = color_fire.detect(frame)
            if confirmed:
                for (x1, y1, x2, y2) in regions:
                    cv2.rectangle(view, (x1, y1), (x2, y2), RED, 3)
                    draw_label(view, "ALOV?", x1, max(y1, 20), RED)
                fire_lines.append("ALOV / YONG'IN EHTIMOLI")

        # --- Ogohlantirish chiqarish
        lines = list(dict.fromkeys(fire_lines + warn_lines))  # takrorlarsiz, yong'in birinchi
        now = time.time()
        if lines:
            flash_on = int(now * 4) % 2 == 0
            draw_alert_banner(view, lines[:4], RED if fire_lines else ORANGE, flash_on)
            if not muted and now - last_sound > args.cooldown:
                play_sound(SOUND_FIRE if fire_lines else SOUND_WARN)
                last_sound = now
            if now - last_snapshot > 5:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(alerts_dir / f"alert_{stamp}.jpg"), view)
                print(f"[{stamp}] " + " | ".join(lines))
                last_snapshot = now

        # --- FPS va holat
        dt = now - fps_t
        fps_t = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0)
        h = view.shape[0]
        status = f"FPS {fps:.1f} | {device} | ovoz: {'O`CHIQ' if muted else 'yoqiq'} | q=chiqish s=skrinshot m=ovoz"
        cv2.putText(view, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)

        cv2.imshow("FactoryWatch - Xavfsizlik monitoringi", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            p = alerts_dir / f"shot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(str(p), view)
            print("Saqlandi:", p)
        if key == ord("m"):
            muted = not muted

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
