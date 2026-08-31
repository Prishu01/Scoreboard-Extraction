# Universal Scoreboard Extractor
**AI-Powered Sports Scoreboard Extraction**

Universal Scoreboard Extractor is a production-quality Computer Vision system that automatically detects sports scoreboards in broadcast video, extracts structured scoring data via Google Gemini Vision AI, stabilizes readings across frames using temporal consensus, and presents results through a professional analytics dashboard.nalytics dashboard.

**Candidate Name: Prish**

---

## Project Overview

Sports broadcast videos contain rich scoreboard information locked inside pixels. ScoreVision automates the full extraction pipeline:

```
Video → Frame Sampling → YOLOv8 Detection → Full-Frame Fallback →
pHash Deduplication → Gemini Vision OCR → JSON Parsing →
Temporal Validation → Structured Output → UI / Export
```

The system was built and validated against a supplied bowling scoreboard video and supports any sport with a visible broadcast scoreboard.

---

## Features

- Automatic scoreboard detection via YOLOv8 with intelligent full-frame fallback
- Perceptual hash (pHash) deduplication — identical frames never re-sent to the API
- Google Gemini Vision AI for sport-aware OCR and field extraction (free tier)
- Temporal validation with anomaly detection across consecutive readings
- Persistent hash → JSON cache — repeat runs are near-instant and use zero API calls
- Professional Streamlit dashboard with Plotly score timeline charts
- CLI and programmatic API (`run_pipeline(video_path)`)
- Excel (.xlsx), PDF, JSON, and CSV export
- Bowling scorecard display (per-player, per-frame, TTL, leader board)
- Team sport display (home/away scores, period, clock, score timeline)

---

## Architecture

### Module Structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web dashboard — upload, config, live logs, results, export |
| `pipeline.py` | End-to-end orchestration: video → frames → detect → VLM → validate → output |
| `detect.py` | YOLOv8 scoreboard detector (`ScoreboardDetector`, `Detection` dataclass) |
| `extract.py` | Crop, pHash dedupe, `HashCache`, `VLMExtractor` (Gemini), `ScoreboardExtractor` |
| `export.py` | Excel and PDF report generation (bowling scorecard + team sport layouts) |
| `cache/` | Persistent pHash → JSON store (auto-created on first run) |
| `.streamlit/config.toml` | Streamlit server config (suppresses torch path warnings) |

### Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│  Input Video                                                    │
└──────────────────────┬──────────────────────────────────────────┘
                       │ OpenCV VideoCapture
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  Frame Sampler  (default: 1 fps, configurable)                  │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  YOLOv8 Detector                                                │
│  ├─ bbox area > 10% of frame  →  crop to scoreboard region      │
│  └─ bbox too small / no detect  →  use full frame (fallback)   │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  pHash Deduplication                                            │
│  ├─ sequential duplicate  →  skip (free)                        │
│  ├─ cache hit (hamming ≤ 8)  →  return cached JSON (free)       │
│  └─ unique frame  →  queue for VLM                              │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  Google Gemini Vision  (gemini-3.6-flash, free tier)            │
│  Batched multi-image calls · auto retry on 429 rate limit       │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  Temporal Validation                                            │
│  Score drops / wild jumps flagged as invalid (kept, not deleted)│
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│  Output: Excel · PDF · JSON · CSV                               │
└─────────────────────────────────────────────────────────────────┘
```

### Video Analysis (Sample Input)

| Property | Value |
|---|---|
| Resolution | 1920 × 1080 |
| FPS | 30 |
| Duration | ~58 seconds |
| Total Frames | 1,735 |
| Scoreboard Type | Bowling — 4 players (J / V / P / T), 10 frames, TTL column |
| Camera Motion | Minimal — scoreboard overlay is static |
| OCR Engine | Google Gemini Vision AI (cloud) |

---

## Installation

### Prerequisites

- **Python 3.12** (recommended — Python 3.14 has protobuf/torch compatibility issues)
- **Google AI Studio API key** — free at [aistudio.google.com](https://aistudio.google.com)

### Step 1 — Navigate to the project

```powershell
cd C:\Users\<you>\Desktop\FOG_ASSIGNMENT
```

### Step 2 — Create a virtual environment

```powershell
# Windows
py -3.12 -m venv .venv312
.venv312\Scripts\activate
```

```bash
# macOS / Linux
python3.12 -m venv .venv312
source .venv312/bin/activate
```

### Step 3 — Install dependencies

```powershell
pip install -r requirements.txt
```

> YOLOv8 weights (`yolov8n.pt`, ~6 MB) are downloaded automatically on first run.

### Step 4 — Get a free Google AI Studio API key

1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Click **Get API key → Create API key**
3. Copy the key — it starts with `AIza...`

---

## Running

### Streamlit Dashboard (Recommended)

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

### Command Line

```powershell
python pipeline.py --input input/bowling_scoreboard.mp4 --output output
```

```powershell
# With options
python pipeline.py `
  --video input/bowling_scoreboard.mp4 `
  --output output `
  --fps 1.0 `
  --conf 0.20 `
  --api-key AIza... `
  --log-level DEBUG
```

### Programmatic API

```python
from pipeline import run_pipeline

results = run_pipeline(
    video_path="input/bowling_scoreboard.mp4",
    output_dir="output",
    sample_fps=1.0,
    api_key="AIza...",
)

for r in results:
    if r.get("valid") and r.get("players"):
        for p in r["players"]:
            print(f"{p['name']}: {p['total']} pts")
```

---

## Using the Dashboard

### 1. Enter your API key
Paste your Google AI Studio key in the **sidebar → Google AI Studio API Key** field.

### 2. Configure settings

| Setting | Default | Description |
|---|---|---|
| Sample rate (fps) | 1.0 | Frames per second to analyse — lower = fewer API calls |
| Weights file | `yolov8n.pt` | YOLO model — keep default unless you have a fine-tuned model |
| Confidence threshold | 0.35 | Lower to 0.15–0.20 if scoreboard is not detected |
| VLM flush interval | 50 | How many sampled frames to buffer before calling Gemini |
| Debug overlay video | off | Renders bounding boxes onto a copy of the video |

### 3. Upload a video
Drag and drop any sports broadcast video.
Supported formats: **MP4 · AVI · MOV · MKV · WMV · FLV**

### 4. Click ▶ Run Pipeline
Live logs stream in real time as each frame is processed.

### 5. Download results

| Button | Format | Contents |
|---|---|---|
| 📊 Excel (.xlsx) | Excel | Formatted scorecard, colour-coded player rows, leader board |
| 📄 PDF Report | PDF | Leader banner, player rankings, frame-by-frame breakdown |
| 📋 JSON (all) | JSON | Every reading including invalid ones |
| ✅ JSON (valid only) | JSON | Only temporally-validated readings |

---

## Output Format

### Bowling
```json
{
  "sport": "bowling",
  "players": [
    {
      "name": "J",
      "frames": [
        { "rolls": ["X"],       "cumulative": 15 },
        { "rolls": ["5", "-"],  "cumulative": 20 },
        { "rolls": ["-", "7"],  "cumulative": 27 },
        { "rolls": ["4", "-"],  "cumulative": 31 }
      ],
      "total": 41,
      "is_active": false
    },
    {
      "name": "V",
      "frames": [
        { "rolls": ["8", "-"],  "cumulative": 8 },
        { "rolls": ["3", "-"],  "cumulative": 11 }
      ],
      "total": 37,
      "is_active": true
    }
  ],
  "timestamp": 52.0,
  "source": "vlm",
  "valid": true
}
```

### Team Sports (basketball, football, soccer, etc.)
```json
{
  "sport": "basketball",
  "home_team": "LAL",
  "away_team": "GSW",
  "home_score": 88,
  "away_score": 92,
  "period": "Q3",
  "game_clock": "4:32",
  "timestamp": 120.0,
  "source": "vlm",
  "valid": true
}
```

---

## Output Files

| File | Description |
|---|---|
| `results/<video>_scoreboard.json` | Full structured result with all readings |
| `results/<video>_scoreboard.csv` | Flat table for spreadsheet analysis |
| `cache/debug_crops/crop_t*.jpg` | Scoreboard crops sent to Gemini (for debugging) |

---

## CLI Reference

```
--video            Path to input video file                  (required)
--output           Output directory                          (default: results)
--fps              Sample rate in frames/sec                 (default: 1.0)
--weights          YOLOv8 weights file or model name         (default: yolov8n.pt)
--conf             YOLO confidence threshold                 (default: 0.35)
--classes          YOLO class IDs to keep (space-separated)  (default: all)
--api-key          Google AI Studio API key
--overlay          Write annotated debug video
--flush-interval   Flush VLM queue every N sampled frames    (default: 50)
--log-level        DEBUG / INFO / WARNING / ERROR            (default: INFO)
```

---

## Environment Variables

```powershell
$env:GOOGLE_API_KEY        = "AIza..."
$env:VLM_MODEL             = "gemini-3.6-flash"   # current working model
$env:SAMPLE_FPS            = "1.0"
$env:CROP_TARGET_WIDTH     = "900"                # px — wider for bowling tables
$env:CROP_PADDING          = "20"                 # px padding around bbox
$env:PHASH_THRESHOLD       = "8"                  # max hamming distance for dedup
$env:MIN_BBOX_AREA_RATIO   = "0.10"               # ignore detections < 10% of frame
$env:SAVE_CROPS            = "1"                  # save debug crops to cache/debug_crops/
$env:CACHE_DIR             = "cache"
```

---

## Troubleshooting

**App won't start — protobuf / metaclass error**
> You are on Python 3.14. Switch to Python 3.12.
```powershell
py -3.12 -m venv .venv312
.venv312\Scripts\activate
pip install -r requirements.txt
```

**`players: []` — scores not extracted**
> Check `cache/debug_crops/` in the app — if the crops show a bowling pin icon instead of the scorecard table, YOLO is detecting the wrong region. Lower confidence to 0.15; the pipeline also falls back to the full frame automatically for small detections.

**404 model not found**
> The Gemini model has been deprecated. Set the current model:
```powershell
$env:VLM_MODEL = "gemini-3.6-flash"
```

**429 rate limit**
> Free tier: 20 requests/day for `gemini-3.6-flash`. The app retries automatically after the delay shown in the error. Reduce sample FPS to 0.25 to cut API calls, or wait for the daily quota to reset at midnight.

**No scoreboard detected**
> Lower YOLO confidence to 0.15 in the sidebar. The pipeline falls back to the full frame when detections are too small, so most videos work even without a fine-tuned model.

**`torch.classes` warnings in terminal**
> Harmless. Suppressed by `.streamlit/config.toml`.

**Force fresh extraction (ignore cache)**
```powershell
Remove-Item -Path "cache\*.json" -Force
```

---

## Limitations

- OCR accuracy depends on Gemini's ability to read stylized/overlaid broadcast fonts
- Free tier allows 20 API requests/day — sufficient for short clips, limiting for full matches
- Player totals may be missed when occluded by animated overlays (e.g. pin diagram)
- YOLO (`yolov8n.pt`) is a generic model — a fine-tuned scoreboard detector would improve detection accuracy

---

## Future Improvements

- Fine-tuned YOLOv8 scoreboard detector trained on labeled broadcast frames (Roboflow)
- GPU-accelerated inference for faster processing
- Real-time streaming pipeline with adaptive sampling on score changes
- Multi-sport scoreboard template library
- Support for Gemini paid tier to remove daily request limits

---

