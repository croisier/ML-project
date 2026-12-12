#!/usr/bin/env bash
# Reproduces every LFW experiment of the report, for ArcFace and Facenet512.
# Run from the repository root, after `pip install -r requirements.txt`:
#
#   bash finetune/run_all.sh               # baseline + adapter (CPU is fine)
#   BACKBONE=1 bash finetune/run_all.sh    # also fine-tune the network's last layers (slow on CPU)
#
# Every step can be re-run: `prepare` resumes where it stopped and `embed` skips
# embeddings that already exist. The full log is appended to data/logs/run_all.log.
set -euo pipefail
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONUNBUFFERED=1   # print progress immediately (python buffers its output when piped)

PY=${PYTHON:-python}
mkdir -p data/logs
LOG=data/logs/run_all.log

run() {
    echo ">>> $(date '+%H:%M:%S') finetune_faces.py $*" | tee -a "$LOG"
    # sed (not grep) to hide TensorFlow start-up noise: keeps the exit status of python
    "$PY" finetune/finetune_faces.py "$@" 2>&1 | sed -E '/^(I0000|WARNING: All log|To enable the following)/d' | tee -a "$LOG"
}

# 1. Detect + align the LFW faces like face_pipeline.py, split people into train / val / test
run prepare --lfw data/lfw

for MODEL in ArcFace Facenet512; do
    # 2. Pretrained embeddings: train (clean + 4 random "1996" views), val, test (8 degradations x 4 severities)
    run embed --model "$MODEL"
    # 3. Fine-tune a residual adapter on top of the frozen network (ArcFace loss)
    run train --model "$MODEL" --mode head
    run embed --model "$MODEL" --adapter
    # 4. (optional) Fine-tune the last layers of the network itself
    if [ "${BACKBONE:-0}" = "1" ]; then
        run train --model "$MODEL" --mode backbone --unfreeze 10 --lr 1e-4 --batch 64 --epochs 10
        run embed --model "$MODEL" --weights "data/models/${MODEL}_backbone.weights.h5" --splits val test
    fi
    # 5. Compare raw / centered / adapter (/ backbone) on people never seen in training
    run evaluate --model "$MODEL"
done

echo "Done. Results: data/results_lfw/<model>/metrics.csv and *.png" | tee -a "$LOG"
