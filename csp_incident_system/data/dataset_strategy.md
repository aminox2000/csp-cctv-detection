# Dataset Strategy for CSP Incident Detection

As of **April 18, 2026**, the strongest public strategy is a **hybrid dataset**:

1. use large public fire/smoke datasets for base detector pretraining
2. use leak/OGI proxy data for vapor plume morphology
3. add **custom CSP CCTV annotations** from the target plant to bridge the domain gap
4. create synthetic HTF vapor scenes because public RGB HTF leak datasets are still scarce

## 1. Recommended public datasets

### Fire and smoke

- **D-Fire**  
  Good for RGB fire/smoke detection with YOLO annotations and many negative images.  
  Link: https://github.com/gaia-solutions-on-demand/DFireDataset

- **LFDN (Large Fire Dataset improved with Negative samples)**  
  Useful because it explicitly includes confusing negative cases such as sunlight, clouds, fog, glares, and red/white distractors.  
  Link: https://mivia.unisa.it/large-fire-dataset-with-negative-samples-lfdn/

- **MIVIA Fire Detection Dataset**  
  Video-based dataset with true fire clips and hard negatives such as smoke/cloud-like distractors.  
  Link: https://mivia.unisa.it/datasets/video-analysis-datasets/fire-detection-dataset/

- **MIVIA Smoke Detection Dataset**  
  Video dataset with long-duration challenging smoke sequences, mountains, sunset glare, and confusing backgrounds.  
  Link: https://mivia.unisa.it/datasets/video-analysis-datasets/smoke-detection-dataset/

- **FIgLib / SmokeyNet dataset**  
  Valuable for early smoke plume appearance under outdoor camera conditions.  
  Reference: https://www.mdpi.com/2072-4292/14/4/1007

- **MmodalFire (2026)**  
  Not CSP-specific, but useful to learn fire vs. water mist / dry ice / interference patterns and to inspire future sensor fusion.  
  Reference: https://www.nature.com/articles/s41597-026-06810-6

### Vapor / leak proxies

- **GasVid / VideoGasNet reference dataset**  
  Strong proxy for leak plume dynamics, especially for temporal learning. The source is methane OGI video rather than RGB CSP footage, so use it for motion/plume priors, not direct deployment.  
  Reference: https://eao.stanford.edu/publications/journal-articles/videogasnet-deep-learning-natural-gas-methane-leak-classification

- **EPA infrared methane leak videos**  
  Public video resources for leak plume examples and weak-label pretraining or qualitative validation.  
  Link: https://www.epa.gov/natural-gas-star-program/videos-about-methane

## 2. Practical merge strategy

### Phase A: base pretraining

Merge:

- D-Fire
- LFDN
- MIVIA Fire
- MIVIA Smoke
- FIgLib

Target labels after remapping:

- `fire`
- `smoke`
- `dust`
- `shadow`
- `steam`
- `weather_glare`
- `background`

### Phase B: leak adaptation

Add:

- GasVid/EPA OGI-derived plume sequences
- manually annotated CSP footage containing:
  - HTF vapor leak
  - steam release
  - dust cloud
  - mirror glare / sun reflection
  - shadow transitions

Remap leak-style plumes to:

- `vapor_leak`
- `steam`

### Phase C: CSP domain adaptation

Collect plant-specific footage from:

- HTF pipes
- expansion joints
- valve clusters
- receiver downcomers
- thermal storage pump bays

Then fine-tune the model on those cameras only.

## 3. Why custom CSP data is mandatory

There is **no widely used public RGB dataset of HTF vapor leaks in CSP plants**.  
So for a NOOR-style deployment, public data is enough for **bootstrap training**, but not for final production calibration.

You should therefore add:

- normal operation footage
- maintenance steam vent footage
- dusty / windy periods
- morning and sunset glare
- CCTV clips from real HTF seepage or controlled safe simulation tests

## 4. Annotation format

Use the project custom JSON schema in:

- `data/dataset/annotations/custom_annotation_schema.json`

Key rules:

- keep every raw annotation in JSON first
- convert to YOLO labels only after QA
- include metadata:
  - camera ID
  - plant zone
  - weather
  - source dataset
  - whether the object is a false positive

## 5. Final dataset structure

```text
dataset/
├── train/
├── val/
├── test/
└── annotations/
```

Recommended split:

- train: 70%
- val: 20%
- test: 10%

Split by **scene and camera**, not by random frames, to avoid leakage.

## 6. Augmentation policy

To mimic CSP operating conditions, use:

- brightness / contrast shifts
- low-light gamma changes
- fog / haze
- Gaussian blur
- motion blur
- small rotations
- mild dust-like occlusion

Do **not** over-augment plume shapes until they become unrealistic.

## 7. Labeling policy for false positives

Explicitly annotate nuisance classes:

- `dust`
- `shadow`
- `steam`
- `weather_glare`

This reduces false alarms much better than treating them as generic background.

## 8. Recommended training plan

1. Pretrain YOLOv8 on D-Fire + LFDN + smoke video frames
2. Add nuisance classes and hard negatives
3. Add leak-proxy data
4. Fine-tune on CSP CCTV data
5. Run error analysis by camera, weather, and time of day

