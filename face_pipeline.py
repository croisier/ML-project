"""
Face recognition pipeline for the CHC archive photos (CS-433 ML4Science).

Runs fully locally: photos never leave the machine (NDA).
Pretrained model weights are downloaded once from the internet on first use.

Usage:
    # 0) Quick test on the first 10 photos
    python face_pipeline.py extract --limit 10 --out results/test

    # 1) Detect faces and compute embeddings on all photos
    python face_pipeline.py extract

    # 2) Group faces that belong to the same person
    python face_pipeline.py cluster

    # Compare another model (use a different output folder)
    python face_pipeline.py extract --model Facenet512 --out results/facenet512
    python face_pipeline.py cluster --out results/facenet512

Install (once):
    pip install deepface tf-keras scikit-learn pillow pandas numpy
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Default location of the archive photos on this machine (kept outside the git repo)
DEFAULT_IMAGES_DIR = r"C:\Users\Utilizador\Downloads\download\Alain Herzog dataset"


DEFAULT_NORMALIZATION = {"ArcFace": "ArcFace", "Facenet512": "Facenet", "Facenet": "Facenet", "VGG-Face": "VGGFace"}


def equalize_contrast(img_bgr):
    """CLAHE on the luminance channel: boosts contrast of dark, faded archive photos."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def session_from_filename(name: str) -> str:
    """Extract the session (film roll) id from the file name, dropping the
    'HZG_NEG' prefix and the frame number:
        HZG_NEG_96_001_01.jpg       -> '96_001'
        HZG_NEG_PRESS_96_006_19.jpg -> 'PRESS_96_006'

    Used later to split train/test by session (near-duplicate photos of the
    same scene must not end up in both splits).
    """
    parts = Path(name).stem.split("_")
    if len(parts) >= 5:
        return "_".join(parts[2:-1])
    return "unknown"


def extract(args):
    # Imported here so that the "cluster" step does not need TensorFlow
    from deepface import DeepFace

    image_dir = Path(args.images)
    out_dir = Path(args.out)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit:
        # Quick test run on the first few images only
        image_paths = image_paths[: args.limit]
    print(f"Found {len(image_paths)} images in {image_dir}")

    # Each model expects its own input normalisation; DeepFace's default ("base")
    # is wrong for ArcFace and makes dark, low-contrast faces collapse
    normalization = args.normalization or DEFAULT_NORMALIZATION.get(args.model, "base")
    print(f"Model {args.model}, input normalization '{normalization}', contrast equalization: {args.equalize}")

    rows, embeddings = [], []
    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path))
        if img is None:
            print(f"[skip] {path.name}: cannot read image")
            continue
        if args.equalize:
            img = equalize_contrast(img)
        try:
            faces = DeepFace.represent(
                img_path=img,
                model_name=args.model,
                detector_backend=args.detector,
                enforce_detection=False,  # do not crash on photos without faces
                align=True,
                normalization=normalization,
            )
        except Exception as e:
            print(f"[skip] {path.name}: {e}")
            continue

        image = Image.open(path).convert("RGB")
        for j, face in enumerate(faces):
            area = face["facial_area"]
            conf = face.get("face_confidence", 0) or 0
            # Drop low-confidence detections and faces too small to be recognisable
            if conf < args.min_confidence or area["w"] < args.min_size or area["h"] < args.min_size:
                continue

            face_id = f"{path.stem}_f{j:03d}"
            crop = image.crop((area["x"], area["y"], area["x"] + area["w"], area["y"] + area["h"]))
            crop.save(crops_dir / f"{face_id}.jpg")

            rows.append({
                "face_id": face_id,
                "image": path.name,
                "session": session_from_filename(path.name),
                "x": area["x"], "y": area["y"], "w": area["w"], "h": area["h"],
                "confidence": conf,
            })
            embeddings.append(face["embedding"])

        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(image_paths)} images processed, {len(rows)} faces so far")

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "faces.csv", index=False)
    np.save(out_dir / "embeddings.npy", np.asarray(embeddings, dtype=np.float32))

    # People counting comes for free: number of detected faces per image
    meta.groupby("image").size().rename("n_faces").to_csv(out_dir / "faces_per_image.csv")
    print(f"Done: {len(meta)} faces from {meta['image'].nunique() if len(meta) else 0} images -> {out_dir}")


def cluster(args):
    from sklearn.cluster import AgglomerativeClustering

    out_dir = Path(args.out)
    meta = pd.read_csv(out_dir / "faces.csv")
    emb = np.load(out_dir / "embeddings.npy")

    # Quality filter: drop tiny faces and faces with a low embedding norm
    # (low norm = low-quality face whose embedding is unreliable)
    norm = np.linalg.norm(emb, axis=1)
    norm_pct = pd.Series(norm).rank(pct=True).to_numpy() * 100
    size = np.minimum(meta["w"].to_numpy(), meta["h"].to_numpy())
    keep = (size >= args.min_size) & (norm_pct > args.min_norm_pct)
    if args.drop_degenerate:
        # Faces flagged by "evaluate_faces.py degenerate" (collapsed embeddings)
        # The flags can come from another model's results (same detector -> same face ids),
        # e.g. use ArcFace's collapsed faces as a quality filter for Facenet512
        flag_dir = Path(args.degenerate_from) if args.degenerate_from else out_dir
        flags = pd.read_csv(flag_dir / "faces_degenerate.csv", usecols=["face_id", "degenerate"])
        bad = set(flags.loc[flags["degenerate"], "face_id"])
        keep &= ~meta["face_id"].isin(bad).to_numpy()
    print(f"Keeping {keep.sum()} / {len(meta)} faces after quality filtering")

    # L2-normalise so that cosine distance is meaningful
    emb = emb[keep] / norm[keep, None]

    # No fixed number of people: merge faces until cosine distance exceeds the threshold
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=args.threshold,
    )
    meta["cluster"] = -1  # -1 = filtered out (low quality)
    meta.loc[keep, "cluster"] = model.fit_predict(emb)
    meta.to_csv(out_dir / "faces_clustered.csv", index=False)

    sizes = meta.loc[meta["cluster"] >= 0, "cluster"].value_counts()
    print(f"{len(sizes)} clusters; {(sizes >= 2).sum()} contain 2+ faces (same person seen several times)")

    # Sanity check without annotation: a person cannot appear twice in the same
    # photo, so a cluster with two faces from the same image is certainly wrong
    clustered = meta[meta["cluster"] >= 0]
    dup = clustered.groupby("cluster")["image"].apply(lambda s: s.duplicated().any())
    bad = dup[dup].index
    in_bad = clustered["cluster"].isin(bad).mean()
    print(f"Impossible clusters (2+ faces from the same photo): {len(bad)} "
          f"({in_bad:.1%} of faces are in one of them)")
    print(f"Largest clusters: {sizes.head(5).tolist()}")

    # Copy crops into one folder per cluster so the team can inspect them by eye (locally only)
    clusters_dir = out_dir / "clusters"
    if clusters_dir.exists():
        shutil.rmtree(clusters_dir)
    for cid in sizes[sizes >= args.min_cluster_size].index:
        target = clusters_dir / f"cluster_{cid:04d}_n{sizes[cid]}"
        target.mkdir(parents=True)
        for face_id in meta.loc[meta["cluster"] == cid, "face_id"]:
            shutil.copy(out_dir / "crops" / f"{face_id}.jpg", target / f"{face_id}.jpg")
    print(f"Cluster folders written to {clusters_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="detect faces and compute embeddings")
    p_ext.add_argument("--images", default=DEFAULT_IMAGES_DIR, help="folder with the archive photos")
    p_ext.add_argument("--out", default="results/arcface", help="output folder")
    p_ext.add_argument("--limit", type=int, default=0, help="process only the first N images (0 = all)")
    p_ext.add_argument("--model", default="ArcFace", help="ArcFace, Facenet512, VGG-Face, ...")
    p_ext.add_argument("--detector", default="retinaface", help="retinaface, mtcnn, opencv, ...")
    p_ext.add_argument("--normalization", default=None,
                       help="input normalization (default: the one matching the model, e.g. ArcFace)")
    p_ext.add_argument("--equalize", action="store_true", help="apply CLAHE contrast equalization first")
    p_ext.add_argument("--min-confidence", type=float, default=0.9)
    p_ext.add_argument("--min-size", type=int, default=24, help="minimum face width/height in pixels")
    p_ext.set_defaults(func=extract)

    p_clu = sub.add_parser("cluster", help="group faces of the same person")
    p_clu.add_argument("--out", default="results/arcface", help="output folder used in the extract step")
    p_clu.add_argument("--threshold", type=float, default=0.5, help="cosine distance threshold")
    p_clu.add_argument("--min-cluster-size", type=int, default=2)
    p_clu.add_argument("--min-size", type=int, default=0, help="drop faces smaller than this (px)")
    p_clu.add_argument("--min-norm-pct", type=float, default=0,
                       help="drop faces whose embedding norm is below this percentile (0-100)")
    p_clu.add_argument("--drop-degenerate", action="store_true",
                       help="drop faces flagged by 'evaluate_faces.py degenerate'")
    p_clu.add_argument("--degenerate-from", default=None,
                       help="results folder whose faces_degenerate.csv to use (default: --out)")
    p_clu.set_defaults(func=cluster)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
