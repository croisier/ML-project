# Face recognition in the EPFL CHC photo archive (CS-433 ML4Science)

Identify and group the people appearing in the Alain Herzog archive photos of 1996
(EPFL Cultural Heritage & Conservation Platform), using pretrained face models, and
make these models robust to the degradations of old film photos.

> **NDA:** the photos and everything derived from them (face crops, embeddings,
> annotations, `results/`) must stay on EPFL machines and must never be pushed
> to this repository. `results/` and `data/` are git-ignored.

## Overview

1. **Archive pipeline** (`face_pipeline.py`, `evaluate_faces.py`)
   1. **Detection**: RetinaFace finds every face in each photo.
   2. **Embedding**: each face becomes a 512-d vector (ArcFace or Facenet512, via DeepFace).
   3. **Quality filter**: ~40% of the archive faces (dark, low-contrast, very small) get
      *collapsed* ArcFace embeddings that all point in the same direction. They are
      detected automatically and removed.
   4. **Clustering**: agglomerative clustering (cosine distance, average linkage)
      groups the faces of the same person.
2. **Fine-tuning on degraded public data** (`finetune/`): the archive has no identity
   labels, so we measure and train on **LFW** (13k photos of 5.7k named people) degraded to
   look like the 1996 scans (colour cast, underexposure, fading, grain, blur, black & white,
   small faces, JPEG). A residual adapter trained with the ArcFace loss on top of the frozen
   models is evaluated on people never seen in training, then applied to the archive.
   See [`finetune/README.md`](finetune/README.md).

Best configuration on the archive: **ArcFace + LFW adapter, ArcFace collapse as quality
filter, threshold 0.65** (`finetune/compare_archive.py`).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # tested with Python 3.11 and 3.13
```

Model weights are downloaded automatically on the first run (photos never leave the machine).

## Reproduce

```bash
PHOTOS="/path/to/Alain Herzog dataset"

# 1. Archive: detect faces + embeddings (~1 h each on a laptop CPU), flag collapsed faces
python face_pipeline.py extract --images "$PHOTOS" --model ArcFace    --out results/arcface
python face_pipeline.py extract --images "$PHOTOS" --model Facenet512 --out results/facenet512
python evaluate_faces.py degenerate --model results/arcface

# Annotation-free check: faces in the same photo are different people
python evaluate_faces.py sameimage --models results/arcface results/facenet512
python evaluate_faces.py sameimage --models results/arcface results/facenet512 --drop-degenerate --degenerate-from results/arcface

# 2. LFW benchmark + adapter training (LFW extracted in data/lfw/, a few hours on a laptop CPU)
bash finetune/run_all.sh

# 3. Apply the adapters to the archive and compare before / after
python finetune/finetune_faces.py apply --model ArcFace    --archive results/arcface
python finetune/finetune_faces.py apply --model Facenet512 --archive results/facenet512
python finetune/compare_archive.py --model ArcFace    --raw results/arcface    --drop-degenerate
python finetune/compare_archive.py --model Facenet512 --raw results/facenet512 --drop-degenerate --degenerate-from results/arcface

# 4. Final clustering with the best configuration
python face_pipeline.py cluster --out results/arcface_adapted --threshold 0.65 --drop-degenerate --degenerate-from results/arcface

# 5. Figures, tables and numbers of the report (report/figures/, every number in numbers.txt)
python report/make_figures.py
python finetune/show_degradations.py "$(ls data/lfw_faces/*/*.jpg | head -1)" --out report/figures/degradations.png
# then compile report/report.tex (pdflatex, bibtex, pdflatex x2)
```

All random choices are seeded (seed 0). Re-running on another machine gives the same splits and degradations;
TensorFlow training can differ in the last digits between hardware.

**Data not in this repository:** the archive photos (NDA, ask the EPFL CHC platform) and LFW
(download link in [`finetune/README.md`](finetune/README.md)).

Optional manual evaluation: `python evaluate_faces.py pairs --n 200 --drop-degenerate`, fill the
`label` column (1 same / 0 different), then `python evaluate_faces.py evaluate --models ...`.

## Files

| File | Content |
|---|---|
| `face_pipeline.py` | face detection, embeddings, quality filtering, clustering |
| `evaluate_faces.py` | diagnostics (collapsed embeddings, face size), same-photo check, pair annotation, model comparison |
| `finetune/degrade.py` | synthetic "1996 film" degradations |
| `finetune/finetune_faces.py` | LFW preparation, embeddings, adapter training (ArcFace loss), evaluation, application to the archive |
| `finetune/compare_archive.py` | label-free before / after comparison of the clustering on the archive |
| `finetune/show_degradations.py` | figure of one face under every degradation |
| `finetune/run_all.sh` | runs the whole LFW experiment |
| `requirements.txt` | exact package versions |
| `report/report.tex`, `report/literature.bib` | the report (IEEE template of the course) |
| `report/make_figures.py` | regenerates every figure, table and number of the report from the results |
