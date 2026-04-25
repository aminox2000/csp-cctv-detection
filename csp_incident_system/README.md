# Multimodal Intelligent Incident Detection and Response System for CSP Plants

Production-ready PFE project for detecting **fire**, **smoke**, and **HTF vapor leaks** in a **Concentrated Solar Power (CSP)** plant using CCTV video streams, then explaining the event with **RAG + LLM** and generating an operational response.

## 1. Project Goal

This system analyzes video from a NOOR-inspired CSP plant and:

- detects fire, smoke, and vapor/HTF leaks
- localizes the event with bounding boxes
- retrieves similar incidents and procedures from a knowledge base
- generates:
  - technical explanation
  - probable cause
  - severity level
  - recommended actions
  - maintenance priority
  - professional email
  - PDF report
  - maintenance ticket

## 2. Architecture

```text
CCTV Video / RTSP
        |
        v
CV Detector (YOLOv8 / fallback demo detector)
        |
        v
Temporal Video Aggregation
        |
        v
Incident Event
        |
        +--> RAG Retrieval (FAISS + Sentence Transformers)
        |          |
        |          v
        |    Similar incidents / procedures / manuals
        |
        +--> LLM Explanation
        |
        +--> Email / PDF / Ticket Generation
        |
        +--> FastAPI + Streamlit Dashboard
```

## 3. Complete Folder Structure

```text
project/
├── .env.example
├── Dockerfile
├── README.md
├── __init__.py
├── api/
│   ├── __init__.py
│   ├── dependencies.py
│   ├── main.py
│   └── schemas.py
├── config/
│   ├── __init__.py
│   ├── contracts.py
│   ├── logging_config.py
│   ├── plant_profile.json
│   ├── plant_profile.yaml
│   └── settings.py
├── cv_module/
│   ├── __init__.py
│   ├── augmentations.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── infer.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── dashboard/
│   └── app.py
├── data/
│   ├── README.md
│   ├── dataset/
│   │   ├── README.md
│   │   ├── annotations/
│   │   │   └── custom_annotation_schema.json
│   │   └── data.yaml
│   ├── dataset_strategy.md
│   ├── knowledge_base/
│   │   ├── emails/
│   │   │   └── example_maintenance_email.md
│   │   ├── incident_reports/
│   │   │   ├── 2024_07_vapor_release_loop_l3.md
│   │   │   └── 2025_11_smoke_near_b12.md
│   │   ├── maintenance_manuals/
│   │   │   └── htf_loop_manual.md
│   │   ├── procedures/
│   │   │   └── emergency_response_htf_leak.md
│   │   └── safety_instructions/
│   │       └── htf_vapor_safety.md
│   └── sample_inputs/
│       ├── example_pipeline_output.json
│       └── sample_incident_event.json
├── llm_module/
│   ├── __init__.py
│   ├── prompts.py
│   └── service.py
├── models/
│   ├── README.md
│   ├── checkpoints/
│   ├── metrics/
│   └── vector_store/
├── notebooks/
│   └── README.md
├── pipeline.py
├── rag_module/
│   ├── __init__.py
│   ├── build_index.py
│   ├── chunking.py
│   ├── loader.py
│   ├── retriever.py
│   └── vector_store.py
├── reports/
│   ├── __init__.py
│   ├── emailer.py
│   ├── generated/
│   │   └── README.md
│   ├── pdf_generator.py
│   ├── service.py
│   ├── templates.py
│   └── ticketing.py
├── requirements.txt
├── scripts/
│   ├── build_vector_store.py
│   └── prepare_dataset.py
├── tests/
│   └── test_templates.py
└── video_processing/
    ├── __init__.py
    └── pipeline.py
```

## 4. Explanation of Each Module

### `config/`

- `settings.py`: central environment-driven configuration
- `contracts.py`: shared dataclasses for detections, incidents, retrieval, explanations, and report artifacts
- `plant_profile.json`: runtime-friendly NOOR-style camera and zone metadata
- `plant_profile.yaml`: human-readable variant of the same plant profile
- `logging_config.py`: shared logging setup

### `cv_module/`

- `model.py`: YOLOv8 detector wrapper and heuristic fallback detector
- `train.py`: model training
- `infer.py`: video inference
- `evaluate.py`: precision, recall, F1, confusion matrix export
- `dataset.py`: annotation conversion, split helpers, dataset manifest
- `augmentations.py`: brightness, fog, blur, rotation, low-light augmentation policy

### `video_processing/`

- `pipeline.py`: frame sampling, temporal smoothing, persistence filtering, incident aggregation

### `rag_module/`

- `loader.py`: loads manuals, emails, reports, and procedures
- `chunking.py`: document chunking
- `vector_store.py`: FAISS index + sentence-transformers embeddings
- `retriever.py`: semantic retrieval with keyword fallback
- `build_index.py`: vector index creation script

### `llm_module/`

- `prompts.py`: structured prompt templates
- `service.py`: OpenAI-compatible explanation generation with offline fallback

### `reports/`

- `templates.py`: email body, ticket, JSON payload rendering
- `pdf_generator.py`: PDF creation
- `ticketing.py`: JSON maintenance ticket
- `emailer.py`: SMTP sending or preview mode
- `service.py`: orchestration of all generated outputs

### `api/`

- `main.py`: FastAPI app with endpoints:
  - `/predict-video`
  - `/retrieve-context`
  - `/generate-report`
  - `/send-email`
- `schemas.py`: request/response contracts
- `dependencies.py`: shared pipeline injection

### `dashboard/`

- `app.py`: Streamlit dashboard with:
  1. live CCTV feed
  2. incident detection
  3. historical similar incidents
  4. generated report
  5. export buttons

### `data/`

- `dataset_strategy.md`: recommended public datasets and merge strategy
- `knowledge_base/`: seed RAG corpus for CSP incidents
- `sample_inputs/`: example event/output payloads

## 5. Computer Vision Design

### Selected model

This implementation uses **YOLOv8** because:

- it is strong for object localization
- it is simple to train and deploy
- it supports real-time CCTV inference
- it is easy to adapt with CSP-specific custom classes

### Detection classes

- target incidents:
  - `fire`
  - `smoke`
  - `vapor_leak`
- nuisance / false positive classes:
  - `dust`
  - `shadow`
  - `steam`
  - `weather_glare`

### Input / output

- input:
  - video file
  - RTSP/CCTV stream
- output:
  - bounding boxes
  - incident class
  - confidence
  - timestamp

## 6. Dataset Strategy Summary

Recommended public sources are listed in [`data/dataset_strategy.md`](./data/dataset_strategy.md).

Main recommendation:

1. pretrain on D-Fire + LFDN + MIVIA
2. add smoke-specific outdoor sequences like FIgLib
3. use GasVid / EPA methane videos as vapor proxy
4. fine-tune on custom CSP footage from the target plant

## 7. RAG Knowledge Base

The retrieval layer indexes:

- historical incident reports
- maintenance manuals
- CSP operating procedures
- HTF leak safety instructions
- previous maintenance emails

Pipeline:

1. load documents
2. chunk them
3. embed with sentence-transformers
4. store vectors in FAISS
5. retrieve top-k relevant chunks after incident detection

## 8. LLM Output Format

The explanation service generates:

1. technical explanation
2. probable cause
3. severity level
4. recommended actions
5. maintenance priority

Example:

> Smoke detected near HTF pipe corridor B-12. Similar incidents previously matched minor HTF leakage and insulation overheating. Estimated severity: medium. Immediate inspection recommended within 15 minutes.

## 9. API Endpoints

### `POST /predict-video`

Upload a video and receive raw detections plus aggregated incidents.

### `POST /retrieve-context`

Send a search query and receive similar incidents / procedures from the RAG store.

### `POST /generate-report`

Send an incident payload and receive:

- retrieved documents
- LLM explanation
- email preview
- PDF path
- maintenance ticket path

### `POST /send-email`

Send the generated email through SMTP.

## 10. Local Run Instructions

### Step 1: create the environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Step 2: install dependencies

```bash
pip install -r project/requirements.txt
```

### Step 3: configure environment variables

PowerShell:

```powershell
Copy-Item project/.env.example project/.env
```

Linux/macOS:

```bash
cp project/.env.example project/.env
```

Then add:

- `OPENAI_API_KEY` if you want real LLM generation
- SMTP credentials if you want email sending
- `DETECTOR_WEIGHTS_PATH` once you train the YOLO model

### Step 4: build the RAG index

```bash
python -m project.scripts.build_vector_store
```

### Step 5: prepare dataset metadata

```bash
python -m project.scripts.prepare_dataset
```

### Step 6: train the detector

```bash
python -m project.cv_module.train --data project/data/dataset/data.yaml --weights yolov8n.pt --epochs 50
```

### Step 7: evaluate the detector

```bash
python -m project.cv_module.evaluate --weights project/models/checkpoints/csp_incident_detector/weights/best.pt --data project/data/dataset/data.yaml
```

### Step 8: run inference on a video

```bash
python -m project.cv_module.infer --source path/to/video.mp4 --camera-id CAM-HTF-07
```

### Step 9: start the API

```bash
uvicorn project.api.main:app --reload --port 8000
```

### Step 10: start the Streamlit dashboard

```bash
streamlit run project/dashboard/app.py
```

## 11. Docker

Build:

```bash
docker build -f project/Dockerfile -t csp-incident-ai .
```

Run API:

```bash
docker run --rm -p 8000:8000 csp-incident-ai
```

Run Streamlit in the same image with an alternate command:

```bash
docker run --rm -p 8501:8501 csp-incident-ai streamlit run project/dashboard/app.py --server.address 0.0.0.0 --server.port 8501
```

## 12. Example Outputs

### Example incident summary

```json
{
  "incident_summary": "Smoke detected near HTF pipe corridor B-12. Similar incidents previously matched minor HTF leakage and insulation overheating. Estimated severity: medium. Immediate inspection recommended within 15 minutes.",
  "maintenance_priority": "P2"
}
```

### Example email subject

```text
[MEDIUM] Smoke | HTF pipe corridor B-12 | CAM-HTF-07
```

## 13. Improvements and Future Work

- replace the heuristic demo detector with fully trained CSP-specific weights
- add multi-camera event fusion
- add thermal camera and SCADA/DCS fusion
- move from frame-level detection to video transformer temporal detection
- add active learning for hard false positives
- integrate CMMS ticket APIs instead of local JSON files
- deploy on edge GPU hardware near the control room

## 14. How to Present This During a Defense

Suggested demo structure:

1. explain the CSP problem and why fire/smoke/HTF leaks matter
2. show the full pipeline from CCTV to operator response
3. present the detector classes and false-positive strategy
4. explain why RAG is useful in industrial operations
5. run a short video demo in Streamlit
6. show generated email, PDF, and ticket
7. discuss limitations:
   - lack of public CSP vapor datasets
   - need for plant-specific fine-tuning
   - importance of operator-in-the-loop validation
8. finish with future work on sensor fusion and real-time deployment

## 15. PFE Value

This project is strong for a final-year defense because it combines:

- computer vision
- video understanding
- retrieval-augmented generation
- LLM-assisted decision support
- backend API engineering
- dashboard development
- industrial deployment thinking
