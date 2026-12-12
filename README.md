# 안전 AI — Worker Safety Monitoring

A simple AI system that watches a camera and warns you when a worker is not wearing safety gear, is too close to a forklift, or when fire appears.

## Features

- Detects safety gear (PPE): helmet, vest, gloves, safety shoes, goggles, and when each one is missing
- Warns when a worker is near a forklift
- Simple fire warning (color-based, demo only)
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

1. Downloads the Construction-PPE dataset
2. Trains the model on a T4 GPU (the `GPU (T4)` cell)
3. Runs a live camera test in the browser with Korean alerts
4. Gives each worker a safety score and PPE rate, and writes a report (`.txt` and `.json`) when you stop the camera

Open it in Colab, choose **Runtime → Change runtime type → T4 GPU**, then run the cells from the top. Skip the old CPU cells and the `files.upload()` cell. Open it in Google Chrome, because the camera needs browser permission.

## Model

- YOLO11n, trained on the Ultralytics Construction-PPE dataset (Google Colab, T4 GPU, 50 epochs)
- Result on the validation set: mAP50 0.758, precision 0.865, recall 0.703
- The trained model is included: `ai-service/models/safety_detector.pt` (about 5.5 MB)
- To train it again, run the Colab notebook and replace this file with the new `best.pt`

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

- Fire detection here is a simple demo. It does not replace a certified fire alarm system.
- The camera does not see what is not in the picture. For example, safety shoes are only checked when the worker's feet are visible.
