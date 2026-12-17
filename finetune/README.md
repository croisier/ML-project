# Fine-tuning the face model on degraded public data

The archive has no identity labels, so we can neither train nor measure accuracy on it.
We use **LFW** (13,233 photos, 5,749 named people) instead, degraded to look like the
1996 CHC scans (`degrade.py`), and fine-tune the model of the archive pipeline
(ArcFace or Facenet512 from DeepFace) with the **ArcFace loss**.

People are split into train / val / test (70 / 15 / 15 of the people with 2+ photos;
people with a single photo go to train), so every metric is on **people never seen in training**.

## Data

Download LFW (`lfw.tgz`, ~200 MB) from <https://ndownloader.figshare.com/files/5976018>
(the official archive used by scikit-learn) and extract it to `data/lfw/`
(one sub-folder per person, 13,233 photos of 5,749 people). `data/` is git-ignored.

## Run everything (from the repository root)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash finetune/run_all.sh               # baseline + adapter, both models
BACKBONE=1 bash finetune/run_all.sh    # + fine-tuning of the network's last layers (GPU recommended)
```

The script can be stopped and re-run: finished steps are skipped (`prepare` resumes, `embed`
skips existing files). Its log is kept in `data/logs/run_all.log`.

## Individual steps

```bash
# 1. Detect + align faces exactly like face_pipeline.py (RetinaFace, align=True), split people
python finetune/finetune_faces.py prepare --lfw data/lfw

# 2. Embeddings of the pretrained model: train (clean + 4 random "1996" views),
#    val, test (clean + 8 degradations x 4 severities)
python finetune/finetune_faces.py embed --model ArcFace

# 3a. Fine-tune a residual adapter on top of the frozen network (CPU, under a minute)
python finetune/finetune_faces.py train --model ArcFace --mode head
python finetune/finetune_faces.py embed --model ArcFace --adapter

# 3b. Fine-tune the last layers of the network itself (GPU recommended)
python finetune/finetune_faces.py train --model ArcFace --mode backbone --unfreeze 10 --lr 1e-4 --batch 64
python finetune/finetune_faces.py embed --model ArcFace --weights data/models/ArcFace_backbone.weights.h5 --splits val test

# 4. Compare raw / centered / adapter / backbone on unseen people
python finetune/finetune_faces.py evaluate --model ArcFace

# 5. Apply the adapter to the archive embeddings (after face_pipeline.py extract), then cluster as before
python finetune/finetune_faces.py apply --model Facenet512 --archive results/facenet512
python face_pipeline.py cluster --out results/facenet512_adapted --drop-degenerate --degenerate-from results/arcface \
    --threshold <clust_threshold printed by evaluate>
```

Replace `ArcFace` by `Facenet512` (and `results/arcface` by `results/facenet512`) for the other model.

## Apply to the CHC archive

```bash
# 1. Archive pipeline (face_pipeline.py), both models, + collapsed-embedding flags
python face_pipeline.py extract --images "<archive folder>" --model ArcFace    --out results/arcface
python face_pipeline.py extract --images "<archive folder>" --model Facenet512 --out results/facenet512
python evaluate_faces.py degenerate --model results/arcface

# 2. Pass the archive embeddings through the adapters trained on LFW
python finetune/finetune_faces.py apply --model ArcFace    --archive results/arcface
python finetune/finetune_faces.py apply --model Facenet512 --archive results/facenet512

# 3. Before / after comparison without labels (two faces of one photo are two people)
python finetune/compare_archive.py --model ArcFace    --raw results/arcface    --drop-degenerate
python finetune/compare_archive.py --model Facenet512 --raw results/facenet512 --drop-degenerate --degenerate-from results/arcface
```

`compare_archive.py` writes `results/<model>_comparison/`: `sweep.csv` (merged faces, impossible
clusters and same-photo false matches for distance thresholds 0.20-0.80 in steps of 0.05),
`exact_cuts.csv` (for each method, the largest threshold keeping at most 0.1%, 1% or 5% of the
faces in impossible clusters, searched over all merge heights of the dendrogram: these are the
values of Table III of the report), `at_lfw_threshold.csv` (both methods at the clustering
threshold chosen on LFW validation people) and `tradeoff.png`.
"Merged" is only a proxy: it counts faces put together with others, right or wrong; "impossible"
clusters (two faces of the same photo) are certainly wrong.

## Outputs (`data/results_lfw/<model>/`)

| File | Content |
|---|---|
| `metrics.csv` | one row per method x degradation x severity: verification AUC, TAR@FAR 1% and 0.1%, collapse rate (same criterion as `evaluate_faces.py degenerate`), clustering pairwise precision / recall / F1 (threshold chosen on validation people) |
| `AUC.png`, `TAR_at_FAR1pct.png`, `collapse.png`, `clust_F1.png` | each metric vs. severity, one panel per degradation, one line per method |

Trained weights are in `data/models/` (with the training arguments and best validation AUC in a `.json`).
The adapters used in the report are also provided in `models/` at the root of the repository.

## Methods compared

| Method | What it is |
|---|---|
| `raw` | pretrained embeddings (baseline) |
| `centered` | subtract the mean training embedding (removes a direction shared by all embeddings), no training |
| `adapter` | frozen network + residual MLP trained with the ArcFace loss on degraded LFW |
| `backbone` | last layers of the network fine-tuned with the ArcFace loss on degraded LFW |

## Notes

* `prepare` disables RetinaFace's upsampling to 1024 px: LFW photos are 250 px, so it only
  made detection 4x slower. Embeddings of our stored crops match `DeepFace.represent` on the
  original photos (cosine similarity 0.96-0.99).
* Degradations are applied to the aligned face crop, so their effect on face *detection* is not measured.
* At most 10 photos per person are used (`--max-per-id`), so a few very frequent people (G. W. Bush has 530 photos) do not dominate training or the evaluation pairs.
* The adapter cannot recover information already lost by a collapsed embedding; the backbone mode can.
