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

On the archive (ArcFace collapse as quality filter), the LFW adapter increases the share of
faces grouped at a fixed rate of impossible clusters for both models: **Facenet512 + adapter**
groups the most faces at 0.1% and 1% impossible clusters, **ArcFace + adapter** at 5%
(`results/<model>_comparison/exact_cuts.csv`). Only the ArcFace clusterings were checked
manually (pairwise precision about 91-93%, `finetune/audit_arc.py`).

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

# 4. Final clustering at the exact cuts with at most 1% of faces in impossible clusters
#    (exact_cuts.csv; with face_pipeline.py these give 87.8% and 90.2% of retained faces grouped):
#    ArcFace + adapter (manually validated) or Facenet512 + adapter
python face_pipeline.py cluster --out results/arcface_adapted    --threshold 0.621 --drop-degenerate --degenerate-from results/arcface
python face_pipeline.py cluster --out results/facenet512_adapted --threshold 0.479 --drop-degenerate --degenerate-from results/arcface

# 5. Figures, tables and numbers of the report (report/figures/, every number in numbers.txt)
python report/make_figures.py
python finetune/show_degradations.py "$(ls data/lfw_faces/*/*.jpg | head -1)" --out report/figures/degradations.png
# then compile report/report.tex (pdflatex, bibtex, pdflatex x2)
```

The LFW experiments use seed 0. Re-running on another machine gives the same splits and degradations;
TensorFlow training can differ in the last digits between hardware.

**Pretrained adapters:** the two adapters trained on LFW are included in `models/`
(4 MB each), with their training settings. Copying them where the scripts expect them
(`mkdir -p data/models && cp models/*_adapter.weights.h5* data/models/`) lets you skip the
*training* and run steps 3 and 4 on the archive directly. Regenerating every figure and table
of the report (step 5) still needs the LFW evaluation results (`data/results_lfw/`), i.e.
running step 2 (`run_all.sh` skips nothing it has not computed).

**Data not in this repository:** the archive photos (NDA, ask the EPFL CHC platform) and LFW
(download link in [`finetune/README.md`](finetune/README.md)).

Separate optional CSV workflow (skip this for the manual validation below): `python evaluate_faces.py pairs --n 200 --drop-degenerate`, fill the
`label` column (1 same / 0 different), then `python evaluate_faces.py evaluate --models ...`.

### Manual validation of archive clusters

Run these commands **one at a time** from the repository root with Python 3.11+
and Tkinter. The audit uses the trained adapter (`data/models/ArcFace_adapter.weights.h5`)
and the 1996 ArcFace outputs (`faces.csv`, `embeddings.npy`, `faces_degenerate.csv`
and `crops/`). It expects 3,809 of 6,331 faces to pass the filter.

Set `ARCHIVE` to the folder containing those outputs. If you followed step 1,
keep the default below. Otherwise, change only this path. The `--archive` option
lets you use an existing folder without moving files or creating a symlink.
Set `PHOTOS` to the folder containing all original photographs.

```bash
ARCHIVE="results/arcface"
PHOTOS="/path/to/Alain Herzog dataset"
```

1. Review the face crops. Press S for same person, D for different people,
   U for unsure or Backspace to undo. Each answer is saved automatically.

   ```bash
   python finetune/audit_arc.py --archive "$ARCHIVE"
   ```

2. After completing the first pass, revisit uncertain pairs using the full photos.

   ```bash
   python finetune/audit_arc.py --archive "$ARCHIVE" --review --photos "$PHOTOS"
   ```

3. For the exploratory adapter-only sample, repeat both passes in order.

   ```bash
   python finetune/audit_arc.py --archive "$ARCHIVE" --extra
   python finetune/audit_arc.py --archive "$ARCHIVE" --extra --review --photos "$PHOTOS"
   ```

For each model, the script selects the largest feasible average-linkage cosine
distance cut in [0.20, 0.80] where at most 1% of retained faces belong to clusters
containing multiple detections from one photo. These are the same exact cuts as in
`results/arcface_comparison/exact_cuts.csv` (`compare_archive.py`): 77.0% of the retained
faces grouped for pretrained ArcFace, 87.8% with the adapter.

One reviewer labels 100 uniformly sampled cross-photo pairs per model (seed 20261217).
The interface hides model names, shuffles pairs and displays shared draws once.
Only unsure pairs are revisited with full photographs. The exploratory, unblinded
extra pass draws 100 previously unseen pairs grouped only by the adapter (seed 20261218).
Individual faces may recur across pairs.

Rerun the same command to resume. Changing `--archive` does not change the output folder. Use `--browse` after context review for read-only
inspection. Pairwise precision excludes unresolved pairs. Wilson 95% intervals are
descriptive. Sampling is reproducible given identical inputs, weights and software.
Human judgments require a reviewer. All audit files stay in ignored
`results/audit_arcface_1996/` (extra pass in `adapter_only/`). Read `summary_crops.txt` after the first pass and `summary_reviewed.txt` after reviewing uncertain pairs. Never commit these files.

## Files

| File | Content |
|---|---|
| `face_pipeline.py` | face detection, embeddings, quality filtering, clustering |
| `evaluate_faces.py` | diagnostics (collapsed embeddings, face size), same-photo check, pair annotation, model comparison |
| `finetune/audit_arc.py` | manual cross-photo pair review and precision estimates |
| `finetune/degrade.py` | synthetic "1996 film" degradations |
| `finetune/finetune_faces.py` | LFW preparation, embeddings, adapter training (ArcFace loss), evaluation, application to the archive |
| `finetune/compare_archive.py` | label-free before / after comparison of the clustering on the archive (threshold sweep and exact cuts) |
| `models/` | the two adapters trained on degraded LFW (ArcFace, Facenet512), with their training settings |
| `finetune/show_degradations.py` | figure of one face under every degradation |
| `finetune/run_all.sh` | runs the whole LFW experiment |
| `requirements.txt` | exact package versions |
| `report/report.tex`, `report/literature.bib` | the report (IEEE template of the course) |
| `report/make_figures.py` | regenerates every figure, the LaTeX tables (`table_*.tex`) and every number (`numbers.txt`) of the report from the results |
