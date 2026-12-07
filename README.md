# Face recognition in the EPFL CHC photo archive (CS-433 ML4Science)

Identify and group the people appearing in the Alain Herzog archive photos
(EPFL Cultural Heritage & Conservation Platform), using pretrained face models.

> **NDA:** the photos and everything derived from them (face crops, embeddings,
> annotations, `results/`) must stay on EPFL machines and must never be pushed
> to this repository or sent to external (AI) services. `.gitignore` excludes them.

## Pipeline

1. **Detection**: RetinaFace finds every face in each photo.
2. **Embedding**: each face becomes a vector (ArcFace or Facenet512, via DeepFace).
3. **Quality filter**: ~50% of the faces (dark, blurry, profile, occluded) get
   *collapsed* ArcFace embeddings that all point in the same direction. They are
   detected automatically and removed.
4. **Clustering**: agglomerative clustering (cosine distance, average linkage)
   groups the faces of the same person.

Best configuration: **Facenet512 embeddings + ArcFace collapse as quality filter,
threshold 0.4**.

## Setup

```
pip install deepface tf-keras scikit-learn pillow pandas numpy matplotlib
```

Model weights are downloaded automatically on first run (photos never leave the machine).
Set the photo folder with `--images "path\to\Alain Herzog dataset"`.

## Reproduce

```
# Detect faces + embeddings (~1 h each on a laptop CPU)
python face_pipeline.py extract --images "<photos>" --model ArcFace    --out results/arcface
python face_pipeline.py extract --images "<photos>" --model Facenet512 --out results/facenet512

# Flag collapsed (low-quality) faces using ArcFace
python evaluate_faces.py degenerate --model results/arcface

# Annotation-free check: faces in the same photo are different people
python evaluate_faces.py sameimage --models results/arcface results/facenet512 --drop-degenerate

# Manual evaluation: sample pairs, fill the "label" column (1 same / 0 different), evaluate
python evaluate_faces.py pairs --n 200 --drop-degenerate
python evaluate_faces.py evaluate --models results/arcface results/facenet512

# Final clustering
python face_pipeline.py cluster --out results/facenet512 --threshold 0.4 --drop-degenerate --degenerate-from results/arcface
```

## Files

| File | Content |
|---|---|
| `face_pipeline.py` | face detection, embeddings, quality filtering, clustering |
| `evaluate_faces.py` | diagnostics (collapsed embeddings, face size), pair annotation, model comparison |
