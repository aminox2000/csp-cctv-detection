# Smart Fire, Smoke, and Vapor Leak Detection for a CSP Plant

This project provides a full end-to-end Python pipeline for real-time CCTV monitoring in a Concentrated Solar Power plant. It detects:

- `Fire`
- `Smoke`
- `Vapor_Leak`

It is designed to start with public datasets and later be fine-tuned with fixed-camera industrial footage from the Noor CSP plant without changing the overall architecture.

## Key Features

- YOLOv8-based object detection pipeline using `yolov8n.pt` by default.
- Unified dataset preparation from multiple public sources.
- Support for `Fire`, `Smoke`, `Vapor_Leak`, and `Normal`.
- Temporal verification that requires persistence across consecutive frames.
- False-alarm reduction using:
  - region size checks
  - brightness and saturation heuristics
  - optical flow
  - smoke vs vapor motion cues
- Real-time inference from webcam, RTSP, or recorded video.
- Alert screenshot storage and CSV logging.
- Flask dashboard with live video, active alarms, statistics, camera selection, and screenshot gallery.
- Noor-compatible fine-tuning script that preserves class mapping and builds on a previous `best.pt`.

## Project Structure

```text
csp_cctv_detection/
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── configs/
│   ├── cameras.json
│   ├── data.yaml
│   └── defaults.yaml
├── models/
├── scripts/
│   ├── finetune_noor.py
│   ├── prepare_dataset.py
│   └── temporal_filter.py
├── inference/
│   └── live_detection.py
├── alerts/
├── outputs/
├── app/
│   ├── dashboard.py
│   ├── static/
│   │   └── dashboard.css
│   └── templates/
│       └── index.html
├── core/
│   ├── alerting.py
│   ├── constants.py
│   ├── heuristics.py
│   ├── pipeline.py
│   └── schemas.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Environment Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install a matching GPU-enabled PyTorch build if you want CUDA training.

Example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Dataset Expectations

### Dataset A

Public fire and smoke data from Roboflow or Kaggle.

Expected semantic classes:

- `Fire`
- `Smoke`

### Dataset B

Gas leak or vapor leak detection datasets exported from Roboflow.

These labels are normalized to:

- `Vapor_Leak`

### Dataset C

Normal industrial and CSP-like scenes without incidents, including:

- empty scenes
- sunlight reflections
- shadows
- steam
- dust
- weather changes
- normal CSP infrastructure

The preparation script can encode normal scenes as:

- full-image `Normal` boxes
- or empty YOLO labels if you pass `--empty-normal-labels`

The project keeps the final class mapping:

- `0 = Fire`
- `1 = Smoke`
- `2 = Vapor_Leak`
- `3 = Normal`

## 1. Prepare the Unified Dataset

Run the dataset preparation script and pass the roots of all source datasets.

```bash
python scripts/prepare_dataset.py ^
  --dataset-a "D:\datasets\public_fire_smoke_1" "D:\datasets\public_fire_smoke_2" ^
  --dataset-b "D:\datasets\gas_leak_dataset" ^
  --dataset-c "D:\datasets\normal_csp_scenes" ^
  --output "C:\Users\hp\Documents\New project\csp_cctv_detection\dataset"
```

What the script does:

- merges all datasets into one unified structure
- renames labels into `Fire`, `Smoke`, `Vapor_Leak`, `Normal`
- accepts YOLO and Pascal VOC annotations
- converts labels to YOLO format
- removes corrupted images by skipping unreadable files
- validates exported labels
- splits data into `train`, `valid`, and `test`
- performs class balancing with augmentation on the training split
- updates `configs/data.yaml`

Useful options:

```bash
python scripts/prepare_dataset.py --help
```

Examples:

```bash
python scripts/prepare_dataset.py ... --empty-normal-labels
python scripts/prepare_dataset.py ... --skip-augmentation
python scripts/prepare_dataset.py ... --max-balance-copies 4
```

## 2. Train YOLOv8

Default training starts from `yolov8n.pt`.

```bash
python train.py --data configs/data.yaml --model yolov8n.pt --epochs 100 --batch 16 --device 0
```

Switch to a larger backbone later if needed:

```bash
python train.py --model yolov8m.pt
python train.py --model yolov8l.pt
```

Training includes:

- image size `640`
- configurable epochs and batch size
- early stopping with `--patience`
- Ultralytics augmentations
- offline weather and blur augmentation from the dataset prep step
- automatic `best.pt` export to `models/best.pt`

## 3. Evaluate the Model

Evaluate on the validation or test split:

```bash
python evaluate.py --model models/best.pt --data configs/data.yaml --split test
```

Outputs include:

- mAP
- precision
- recall
- plots from Ultralytics
- `outputs/evaluation/csp_eval/metrics_summary.json`

## 4. Real-Time CCTV Inference

Run real-time inference on:

- webcam
- RTSP stream
- video file

Webcam example:

```bash
python inference/live_detection.py --model models/best.pt --source 0 --camera-id CAM-01
```

RTSP example:

```bash
python inference/live_detection.py --model models/best.pt --source "rtsp://user:password@192.168.1.30/stream1" --camera-id CAM-HTF
```

Video file example:

```bash
python inference/live_detection.py --model models/best.pt --source "videos/demo_csp_scene.mp4" --camera-id DEMO-01 --save-video
```

What happens during inference:

- YOLOv8 runs on each frame
- heuristics remove obvious reflections, clouds, and dust-like noise
- the temporal filter confirms alarms only after persistence across frames
- detections are drawn with class, confidence, timestamp, and camera ID
- confirmed alarms save screenshots to `alerts/`
- CSV logs are written to `outputs/<camera>_alerts.csv`

CSV format:

```text
Timestamp,Camera,Class,Confidence,Image
```

Exit the OpenCV preview with `q` or `Esc`.

## 5. Temporal Verification Logic

The temporal filter is implemented in `scripts/temporal_filter.py`.

An alarm is triggered only if:

- the same hazard persists across at least 3 consecutive frames
- average confidence is above `0.7`
- the tracked region grows or remains stable enough to look natural

This reduces:

- one-frame flashes
- isolated specular reflections
- transient sensor noise

## 6. False Alarm Reduction Strategy

The project includes a heuristic layer in `core/heuristics.py`.

Implemented checks:

- ignore very small bright regions
- suppress sunlight-like reflections for `Fire`
- suppress slow giant bright plumes that behave more like clouds or shadows
- suppress dust-like horizontal motion for `Smoke`
- refine `Smoke` vs `Vapor_Leak` using whiteness, darkness, motion, and spread direction

This layer is intentionally modular so it can later be replaced or improved with Noor-specific rules.

## 7. Dashboard Usage

This project uses Flask, not Streamlit.

Launch the dashboard:

```bash
python app/dashboard.py --model models/best.pt --host 0.0.0.0 --port 8050
```

Then open:

```text
http://127.0.0.1:8050
```

Dashboard features:

- live annotated video feed
- camera selector from `configs/cameras.json`
- running counts for fire, smoke, and vapor leak alarms
- active alarms panel
- saved screenshot gallery

To add real CSP cameras later, update `configs/cameras.json` with the new RTSP endpoints and IDs.

## 8. Fine-Tune with Noor CSP Data

When Noor CCTV footage becomes available, prepare it in the same YOLO structure and keep the same classes:

- `Fire`
- `Smoke`
- `Vapor_Leak`
- `Normal`

Then fine-tune from the existing checkpoint:

```bash
python scripts/finetune_noor.py --weights models/best.pt --data configs/noor_data.yaml --epochs 60 --freeze 10
```

The fine-tuning script:

- loads the previous `best.pt`
- verifies that the class order is unchanged
- uses a lower learning rate
- freezes early layers by default to preserve generic knowledge
- writes the adapted model to `models/noor_best.pt`

## 9. Recommended Workflow

1. Export public datasets to YOLO format where possible.
2. Run `scripts/prepare_dataset.py`.
3. Train with `python train.py`.
4. Evaluate with `python evaluate.py`.
5. Test real-time inference with a recorded video.
6. Launch the Flask dashboard.
7. Replace dataset paths and fine-tune with Noor footage later.

## 10. Notes for Noor Deployment

The codebase was structured so that future Noor integration only requires:

- a new dataset root
- a Noor-specific `data.yaml`
- optionally a Noor camera list in `configs/cameras.json`
- optionally retraining or fine-tuning from `models/best.pt`

The shared runtime architecture remains the same:

- dataset preparation
- YOLO training
- temporal verification
- heuristic false-alarm reduction
- live inference
- dashboard monitoring

## 11. Important Paths

- Dataset config: `configs/data.yaml`
- Default checkpoint export: `models/best.pt`
- Noor checkpoint export: `models/noor_best.pt`
- Alert screenshots: `alerts/`
- Alert CSV logs: `outputs/*.csv`
- Dataset summary: `outputs/dataset_summary.json`

## 12. Next Improvements

Good next steps when real plant data is available:

- add plant-zone masks per camera
- add camera-specific exclusion zones for sun glare
- train with seasonal weather samples
- add PTZ or multi-camera correlation logic
- add MQTT, email, or SCADA alert forwarding
- export ONNX or TensorRT for edge deployment

