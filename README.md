# 안전 AI — Worker Safety Monitoring

A simple AI system that watches a camera and warns you when a worker is not wearing safety gear, is too close to a forklift, or when fire appears.

## Features

- Detects safety gear (PPE): helmet, vest, gloves, safety shoes, goggles, and when each one is missing
- Warns when a worker is near a forklift
- Fire and smoke detection in the Colab notebook (YOLO model trained on D-Fire): smoke is shown as an early fire warning
- Live alerts on the camera screen in Korean, with a warning sound
- Alert history on the dashboard in real time (Socket.IO)

## How it works

```
Camera (browser) → frontend → backend /api/detect → ai-service /predict (YOLO)
                                   │
                                   └─ alerts → Socket.IO → dashboard
```

## Project structure

```
안전/
├── ai-service/    Python, FastAPI, YOLO model   (port 8000)
├── backend/       NestJS API + Socket.IO         (port 3001)
├── frontend/      Next.js dashboard with camera  (port 3000)
├── notebooks/     Google Colab notebook: training + camera test + safety report
└── package.json   setup / start / stop scripts
```

## Colab notebook

`notebooks/AI_Worker_Safety_Monitoring.ipynb` does everything in Google Colab:

1. Downloads the Construction-PPE dataset and trains the PPE model on a T4 GPU (the `GPU (T4)` cell)
2. Trains a fire and smoke model on the D-Fire dataset (the `YONG'IN / TUTUN MODELI` cell, about 70 minutes on a T4)
3. Tests with a **live camera** or with **uploaded images**, with Korean alerts and a warning sound
4. Gives each worker a safety score and PPE rate, and writes a report (`.txt` and `.json`) when you stop the camera

### Quick test (no training)

1. Open the notebook in Google Chrome (the camera needs browser permission)
2. Run the `1) JONLI KAMERA` and `2) RASM TAHLILI` cells. They install `ultralytics` if needed and download the trained model from this repository
3. In the last cell `▶ TEST`, choose **Jonli kamera** (live camera) or **Rasm yuklash** (upload images) and run it

It works on a GPU or a CPU runtime. On a CPU the live camera is slower (about 1–2 FPS).

## Model

- YOLO11n, trained on the Ultralytics Construction-PPE dataset (Google Colab, T4 GPU, 50 epochs)
- Result on the validation set: mAP50 0.758, precision 0.865, recall 0.703
- The trained model is included: `ai-service/models/safety_detector.pt` (about 5.5 MB)
- To train it again, run the Colab notebook and replace this file with the new `best.pt`

Fire and smoke model (Colab notebook):

- YOLO11n, trained on the D-Fire dataset (14,122 images) plus 800 construction photos with no fire, so yellow helmets and orange vests are not taken for fire
- Result on the validation set: mAP50 0.715 (smoke 0.782, fire 0.648)
- On 200 construction photos with no fire: 0 false fire and 0 false smoke alerts
- The model file is not in this repository yet. When it is added as `ai-service/models/fire_smoke.pt`, the notebook loads it automatically

## Requirements

- Node.js 20 or newer
- Python 3.10 or newer
- macOS or Linux (the `stop` script uses `lsof`)

## Setup

```bash
npm run setup
```

This installs the Node packages and creates a Python virtual environment in `ai-service/.venv`.

## Run

```bash
npm start       # starts ai-service, backend and frontend
npm run stop    # stops all of them
```

Then open http://localhost:3000 and click **카메라 시작**.

### Camera test without the web app

```bash
cd ai-service
.venv/bin/python safety_cam.py --model models/safety_detector.pt
```

Keys: `q` quit, `s` screenshot, `m` sound on/off.

## Notes

- Fire and smoke detection here is a demo. It does not replace a certified fire alarm system.
- The web app (`ai-service/app.py`) still uses the simple color-based fire check. The trained fire model is used only in the Colab notebook for now.
- The camera does not see what is not in the picture. For example, safety shoes are only checked when the worker's feet are visible.
