"""
Evaluation of face recognition models on the CHC archive photos (CS-433 ML4Science).

Runs fully locally (NDA): annotation images are written inside results/,
which is excluded from git.

Steps:
    # 1) Sample face pairs to annotate by hand (uses the ArcFace results to pick pairs)
    python evaluate_faces.py pairs --ref results/arcface --n 200

    # 2) Open results/annotation/pairs.csv in Excel and fill the "label" column:
    #       1 = same person, 0 = different person, leave empty if unsure
    #    The images to look at are in results/annotation/pairs/pair_XXXX.jpg

    # 3) Compare models (and thresholds) on the annotated pairs
    python evaluate_faces.py evaluate --models results/arcface results/facenet512

    # Annotation-free check: faces from the same photo are always different people
    python evaluate_faces.py sameimage --models results/arcface results/facenet512
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]


# Folder whose faces_degenerate.csv is used by --drop-degenerate (set by --degenerate-from).
# None = each model's own flags. The flags can come from another model (same detector ->
# same face ids), e.g. ArcFace's collapsed faces as the quality filter for Facenet512.
DEGENERATE_FROM = None


def load_results(folder, drop_degenerate=False):
    """Load face metadata and L2-normalised embeddings of one model.

    With drop_degenerate, faces flagged by the "degenerate" command
    (collapsed embeddings) are removed.
    """
    folder = Path(folder)
    meta = pd.read_csv(folder / "faces.csv")
    emb = np.load(folder / "embeddings.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    if drop_degenerate:
        flag_dir = Path(DEGENERATE_FROM) if DEGENERATE_FROM else folder
        flags = pd.read_csv(flag_dir / "faces_degenerate.csv", usecols=["face_id", "degenerate"])
        bad = set(flags.loc[flags["degenerate"], "face_id"])
        keep = ~meta["face_id"].isin(bad).to_numpy()
        meta, emb = meta[keep].reset_index(drop=True), emb[keep]
    return meta, emb


def cosine_distance(emb, idx_a, idx_b):
    return 1.0 - np.sum(emb[idx_a] * emb[idx_b], axis=1)


# ---------------------------------------------------------------------------
# 1) Pair sampling for manual annotation
# ---------------------------------------------------------------------------
def make_pairs(args):
    rng = np.random.default_rng(args.seed)
    ref = Path(args.ref)
    meta, emb = load_results(ref, args.drop_degenerate)
    out_dir = Path(args.out)
    img_dir = out_dir / "pairs"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Candidate pairs: random anchors vs. all faces from OTHER photos
    # (faces from the same photo are trivially different people)
    n_anchors = min(args.anchors, len(meta))
    anchors = rng.choice(len(meta), size=n_anchors, replace=False)
    dist = 1.0 - emb[anchors] @ emb.T
    images = meta["image"].to_numpy()
    same_image = images[anchors][:, None] == images[None, :]
    dist[same_image] = np.inf

    # Stratify by distance so that pairs cover both "clearly same", "clearly
    # different" and the uncertain region around the decision threshold
    bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 2.0]
    per_bin = args.n // (len(bins) - 1)
    chosen = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        a_idx, b_idx = np.where((dist >= lo) & (dist < hi))
        if len(a_idx) == 0:
            continue
        pick = rng.choice(len(a_idx), size=min(per_bin, len(a_idx)), replace=False)
        for k in pick:
            chosen.append((anchors[a_idx[k]], b_idx[k]))

    # Remove duplicate pairs (a, b) / (b, a) and shuffle so the annotator
    # does not see the pairs ordered by distance (avoids biased labels)
    chosen = list({tuple(sorted(p)) for p in chosen})
    rng.shuffle(chosen)

    rows = []
    for k, (a, b) in enumerate(chosen):
        pair_id = f"pair_{k:04d}"
        fa, fb = meta.loc[a, "face_id"], meta.loc[b, "face_id"]
        side_by_side(ref / "crops" / f"{fa}.jpg", ref / "crops" / f"{fb}.jpg", pair_id).save(img_dir / f"{pair_id}.jpg")
        rows.append({"pair_id": pair_id, "face_a": fa, "face_b": fb, "label": ""})

    pd.DataFrame(rows).to_csv(out_dir / "pairs.csv", index=False)
    print(f"{len(rows)} pairs written to {out_dir / 'pairs.csv'}; images in {img_dir}")
    print("Fill the 'label' column: 1 = same person, 0 = different, empty = unsure")


def side_by_side(path_a, path_b, title, size=200):
    """Put two face crops next to each other in one image for annotation."""
    a = Image.open(path_a).convert("RGB").resize((size, size))
    b = Image.open(path_b).convert("RGB").resize((size, size))
    canvas = Image.new("RGB", (2 * size + 10, size + 24), "white")
    canvas.paste(a, (0, 24))
    canvas.paste(b, (size + 10, 24))
    ImageDraw.Draw(canvas).text((4, 4), title, fill="black")
    return canvas


# ---------------------------------------------------------------------------
# 2) Evaluation on annotated pairs
# ---------------------------------------------------------------------------
def evaluate(args):
    from sklearn.metrics import roc_auc_score, roc_curve

    pairs = read_annotations(args.pairs)
    pairs = pairs[pairs["label"].isin([0, 1, "0", "1"])].copy()
    pairs["label"] = pairs["label"].astype(int)
    print(f"{len(pairs)} annotated pairs ({pairs['label'].sum()} same, {(pairs['label'] == 0).sum()} different)\n")

    summary, curves = [], {}
    for folder in args.models:
        meta, emb = load_results(folder, args.drop_degenerate)
        index = {fid: i for i, fid in enumerate(meta["face_id"])}
        # Keep only pairs whose two faces were detected by this model's run
        ok = pairs["face_a"].isin(index) & pairs["face_b"].isin(index)
        p = pairs[ok]
        d = cosine_distance(emb, p["face_a"].map(index).to_numpy(), p["face_b"].map(index).to_numpy())
        y = p["label"].to_numpy()
        score = -d  # smaller distance = more likely the same person

        name = Path(folder).name
        row = {"model": name, "n_pairs": len(p), "AUC": roc_auc_score(y, score)}
        for t in THRESHOLDS:
            pred = (d < t).astype(int)
            row[f"acc@{t}"] = (pred == y).mean()
        # Best threshold on these pairs (optimistic: chosen on the same data)
        candidates = np.unique(d)
        accs = [((d < t).astype(int) == y).mean() for t in candidates]
        best = int(np.argmax(accs))
        row["best_thr"], row["best_acc"] = candidates[best], accs[best]
        summary.append(row)
        curves[name] = roc_curve(y, score)

    table = pd.DataFrame(summary).round(3)
    print(table.to_string(index=False))
    out = Path(args.pairs).parent / "evaluation_summary.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved to {out}")
    plot_roc(curves, Path(args.pairs).parent / "roc.png")


def read_annotations(path):
    """Read the annotated pairs file, tolerating what Excel does to CSV files.

    Handles "," or ";" separators, a UTF-8 BOM, extra spaces in headers,
    headers imported as a data row (Column1, Column2, ...) and .xlsx files.
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, header=None, dtype=str)
    else:
        df = pd.read_csv(path, sep=None, engine="python", header=None, dtype=str, encoding="utf-8-sig")

    # Find the header row (the one containing "pair_id") and use it as column names
    clean = df.apply(lambda col: col.astype(str).str.strip().str.lower())
    header_rows = np.where((clean == "pair_id").any(axis=1))[0]
    if len(header_rows) == 0:
        raise SystemExit(f"Could not find the header row with 'pair_id' in {path}.\n"
                         f"First lines read:\n{df.head(3).to_string()}")
    h = header_rows[0]
    df.columns = clean.iloc[h].tolist()
    df = df.iloc[h + 1:].reset_index(drop=True)

    missing = {"face_a", "face_b", "label"} - set(df.columns)
    if missing:
        raise SystemExit(f"Columns {missing} not found in {path}. Columns found: {list(df.columns)}")

    for col in ["pair_id", "face_a", "face_b"]:
        df[col] = df[col].str.strip()
    # Accept 1 / 0 / 1.0 / 0.0; anything else (empty, "?") counts as unsure
    df["label"] = pd.to_numeric(df["label"].str.strip().str.replace(",", "."), errors="coerce")
    return df


def plot_roc(curves, path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping ROC plot (pip install matplotlib)")
        return
    plt.figure(figsize=(4, 4))
    for name, (fpr, tpr, _) in curves.items():
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    print(f"ROC curve saved to {path}")


# ---------------------------------------------------------------------------
# 3) Annotation-free check: faces in the same photo are different people
# ---------------------------------------------------------------------------
def same_image_check(args):
    """False-match rate on pairs that are known negatives (same photo)."""
    rows, by_size = [], []
    size_bins = [0, 30, 40, 60, 80, 10_000]
    size_labels = ["<30px", "30-40px", "40-60px", "60-80px", ">80px"]
    for folder in args.models:
        meta, emb = load_results(folder, args.drop_degenerate)
        face_size = np.minimum(meta["w"].to_numpy(), meta["h"].to_numpy())
        dists, pair_size = [], []
        for _, idx in meta.groupby("image").indices.items():
            if len(idx) < 2:
                continue
            sub = emb[idx]
            d = 1.0 - sub @ sub.T
            i, j = np.triu_indices(len(idx), k=1)
            dists.append(d[i, j])
            # A pair is as hard as its smallest face
            pair_size.append(np.minimum(face_size[idx][i], face_size[idx][j]))
        dists, pair_size = np.concatenate(dists), np.concatenate(pair_size)
        name = Path(folder).name

        row = {"model": name, "n_negative_pairs": len(dists), "near_identical(<0.01)": (dists < 0.01).mean()}
        for t in THRESHOLDS:
            # Fraction of different people the model would wrongly merge
            row[f"false_match@{t}"] = (dists < t).mean()
        rows.append(row)

        # Same check split by face size, to see whether small faces cause the errors
        bucket = pd.cut(pair_size, size_bins, labels=size_labels, right=False)
        for label in size_labels:
            mask = np.asarray(bucket == label)
            if mask.sum() == 0:
                continue
            by_size.append({
                "model": name, "smallest_face": label, "n_pairs": int(mask.sum()),
                "false_match@0.3": (dists[mask] < 0.3).mean(),
                "false_match@0.5": (dists[mask] < 0.5).mean(),
            })

    fmt = lambda x: f"{x:.4f}"
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    print("\nBy size of the smallest face in the pair:")
    print(pd.DataFrame(by_size).to_string(index=False, float_format=fmt))

    # Face size distribution, to choose a sensible --min-size
    for folder in args.models:
        meta, _ = load_results(folder, args.drop_degenerate)
        s = np.minimum(meta["w"], meta["h"])
        print(f"\n{Path(folder).name}: face size (px) quartiles = {np.percentile(s, [25, 50, 75]).round(0).tolist()}")


# ---------------------------------------------------------------------------
# 4) Diagnostics: why do different people get near-identical embeddings?
# ---------------------------------------------------------------------------
def box_iou(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def inspect(args):
    rng = np.random.default_rng(0)
    folder = Path(args.model)
    meta, emb = load_results(folder)
    boxes = meta[["x", "y", "w", "h"]].to_numpy()

    # a) Are embeddings collapsed? Random pairs from different photos are
    #    almost always different people, so their distance should be large (~0.8-1.0)
    a = rng.integers(len(meta), size=20000)
    b = rng.integers(len(meta), size=20000)
    keep = meta["image"].to_numpy()[a] != meta["image"].to_numpy()[b]
    a, b = a[keep], b[keep]
    centered = emb - emb.mean(axis=0)  # remove the direction shared by all faces
    centered /= np.linalg.norm(centered, axis=1, keepdims=True)
    print("Median distance between random faces (should be ~0.8-1.0):")
    print(f"  raw:      {np.median(cosine_distance(emb, a, b)):.3f}")
    print(f"  centered: {np.median(cosine_distance(centered, a, b)):.3f}")

    # b) Same-photo pairs (known different people): duplicates and false matches
    pairs = []
    for _, idx in meta.groupby("image").indices.items():
        if len(idx) < 2:
            continue
        i, j = np.triu_indices(len(idx), k=1)
        pairs.append(np.stack([idx[i], idx[j]], axis=1))
    pairs = np.concatenate(pairs)
    d_raw = cosine_distance(emb, pairs[:, 0], pairs[:, 1])
    d_cen = cosine_distance(centered, pairs[:, 0], pairs[:, 1])

    near = pairs[d_raw < 0.01]
    ious = np.array([box_iou(boxes[p], boxes[q]) for p, q in near]) if len(near) else np.array([])
    print(f"\nSame-photo pairs with near-identical embeddings: {len(near)}")
    if len(near):
        print(f"  of which overlapping boxes (IoU > 0.3, same face detected twice): {(ious > 0.3).mean():.1%}")

    print("\nFalse matches on same-photo pairs, raw vs centered embeddings:")
    for t in THRESHOLDS:
        print(f"  @{t}: raw {(d_raw < t).mean():.4f}   centered {(d_cen < t).mean():.4f}")

    # c) Export the worst pairs to look at them by eye (local only)
    out = folder / "inspect"
    out.mkdir(exist_ok=True)
    worst = np.argsort(d_raw)[: args.n]
    for k, w in enumerate(worst):
        p, q = pairs[w]
        fa, fb = meta.loc[p, "face_id"], meta.loc[q, "face_id"]
        title = f"d={d_raw[w]:.3f} sizes={boxes[p][2]}/{boxes[q][2]}px iou={box_iou(boxes[p], boxes[q]):.2f}"
        side_by_side(folder / "crops" / f"{fa}.jpg", folder / "crops" / f"{fb}.jpg", title).save(out / f"worst_{k:03d}.jpg")
    print(f"\n{len(worst)} worst same-photo pairs saved to {out} (look at them!)")


# ---------------------------------------------------------------------------
# 5) Quality filtering: which faces can we trust?
# ---------------------------------------------------------------------------
def quality(args):
    """Use face size and raw embedding norm as quality scores.

    For ArcFace-like models the norm of the (un-normalised) embedding is known
    to correlate with face image quality (MagFace, AdaFace): blurry, tiny or
    occluded faces get small norms and collapse to similar directions.
    """
    folder = Path(args.model)
    meta = pd.read_csv(folder / "faces.csv")
    raw = np.load(folder / "embeddings.npy")
    norm = np.linalg.norm(raw, axis=1)
    emb = raw / norm[:, None]
    size = np.minimum(meta["w"].to_numpy(), meta["h"].to_numpy())
    norm_pct = pd.Series(norm).rank(pct=True).to_numpy() * 100  # percentile of each face

    # All same-photo pairs (known different people)
    pairs = []
    for _, idx in meta.groupby("image").indices.items():
        if len(idx) < 2:
            continue
        i, j = np.triu_indices(len(idx), k=1)
        pairs.append(np.stack([idx[i], idx[j]], axis=1))
    pairs = np.concatenate(pairs)
    d = cosine_distance(emb, pairs[:, 0], pairs[:, 1])

    # a) Error rate as a function of the weaker face's norm
    weak_norm = np.minimum(norm_pct[pairs[:, 0]], norm_pct[pairs[:, 1]])
    print("False matches on same-photo pairs by embedding-norm quintile of the weaker face:")
    for lo in range(0, 100, 20):
        m = (weak_norm > lo) & (weak_norm <= lo + 20)
        print(f"  norm pct {lo:>2}-{lo + 20:<3}: n={m.sum():>6}  near_identical={(d[m] < 0.01).mean():.3f}"
              f"  false@0.3={(d[m] < 0.3).mean():.3f}  false@0.5={(d[m] < 0.5).mean():.3f}")

    # b) Grid of filters: how many faces we keep vs. how clean the rest is
    print("\nFilter grid (pairs where BOTH faces pass the filter):")
    rows = []
    for min_size in [0, 40, 60, 80]:
        for min_pct in [0, 20, 40, 60]:
            keep = (size >= min_size) & (norm_pct > min_pct)
            m = keep[pairs[:, 0]] & keep[pairs[:, 1]]
            rows.append({
                "min_size": min_size, "min_norm_pct": min_pct,
                "faces_kept": int(keep.sum()), "pairs": int(m.sum()),
                "false@0.3": (d[m] < 0.3).mean() if m.any() else np.nan,
                "false@0.5": (d[m] < 0.5).mean() if m.any() else np.nan,
            })
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ---------------------------------------------------------------------------
# 6) Degenerate embeddings: bad faces, or a problem in the preprocessing?
# ---------------------------------------------------------------------------
def degenerate(args):
    rng = np.random.default_rng(0)
    folder = Path(args.model)
    meta = pd.read_csv(folder / "faces.csv")
    raw = np.load(folder / "embeddings.npy")
    norm = np.linalg.norm(raw, axis=1)
    emb = raw / norm[:, None]

    # "Hub" direction = mean direction of the highest-norm faces, where all
    # embeddings collapse. Faces close to it are flagged as degenerate.
    top = norm >= np.percentile(norm, 80)
    hub = emb[top].mean(axis=0)
    hub /= np.linalg.norm(hub)
    dist_to_hub = 1.0 - emb @ hub
    meta["degenerate"] = dist_to_hub < args.radius
    meta["norm"] = norm
    print(f"Degenerate faces (cosine distance to hub < {args.radius}): "
          f"{meta['degenerate'].sum()} / {len(meta)} ({meta['degenerate'].mean():.1%})")

    # a) Are they concentrated in some photos?
    per_image = meta.groupby("image")["degenerate"].mean()
    print(f"Photos where >50% of faces are degenerate: {(per_image > 0.5).sum()} / {len(per_image)}")
    print(f"Photos with no degenerate face:            {(per_image == 0).sum()} / {len(per_image)}")

    # b) Do degenerate faces look different? Brightness/contrast/size of our own crops
    stats = []
    for fid in meta["face_id"]:
        a = np.asarray(Image.open(folder / "crops" / f"{fid}.jpg").convert("L"), dtype=np.float32)
        stats.append((a.mean(), a.std()))
    meta["brightness"], meta["contrast"] = np.array(stats).T
    meta["size"] = np.minimum(meta["w"], meta["h"])
    cols = ["size", "confidence", "brightness", "contrast", "norm"]
    print("\nMedian properties (degenerate vs. ok):")
    print(meta.groupby("degenerate")[cols].median().round(2).to_string())
    meta.to_csv(folder / "faces_degenerate.csv", index=False)

    # c) Contact sheets to look at by eye (local only)
    out = folder / "degenerate"
    out.mkdir(exist_ok=True)
    for flag, name in [(True, "degenerate"), (False, "ok")]:
        ids = meta.loc[meta["degenerate"] == flag, "face_id"].to_numpy()
        ids = rng.choice(ids, size=min(48, len(ids)), replace=False)
        contact_sheet([folder / "crops" / f"{i}.jpg" for i in ids]).save(out / f"sheet_{name}.jpg")
    print(f"\nContact sheets saved in {out}: sheet_degenerate.jpg and sheet_ok.jpg")

    # d) Re-embed some crops directly with different preprocessing variants.
    #    Random faces are mostly different people, so their median pairwise
    #    distance should be large (~0.8-1.0); a small value means collapse.
    if args.reembed > 0:
        import cv2
        from deepface import DeepFace

        deg_ids = rng.choice(meta.loc[meta["degenerate"], "face_id"].to_numpy(),
                             size=min(args.reembed, int(meta["degenerate"].sum())), replace=False)
        ok_ids = rng.choice(meta.loc[~meta["degenerate"], "face_id"].to_numpy(),
                            size=min(args.reembed, int((~meta["degenerate"]).sum())), replace=False)
        variants = [("base", False), (args.model_name, False), (args.model_name, True)]

        print(f"\nRe-embedding {len(deg_ids)} degenerate + {len(ok_ids)} ok crops with different preprocessing")
        print("(median distance between different faces; should be ~0.8-1.0)")
        for normalization, equalize in variants:
            result = {}
            for label, ids in [("degenerate", deg_ids), ("ok", ok_ids)]:
                vecs = []
                for fid in ids:
                    img = cv2.imread(str(folder / "crops" / f"{fid}.jpg"))
                    if equalize:
                        img = equalize_contrast(img)
                    r = DeepFace.represent(img_path=img, model_name=args.model_name,
                                           detector_backend="skip", normalization=normalization)
                    vecs.append(r[0]["embedding"])
                vecs = np.asarray(vecs, dtype=np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                d = 1.0 - vecs @ vecs.T
                result[label] = np.median(d[np.triu_indices(len(vecs), k=1)])
            name = f"normalization={normalization}" + (" + contrast equalization" if equalize else "")
            print(f"  {name:<50} degenerate faces: {result['degenerate']:.3f}   ok faces: {result['ok']:.3f}")


def equalize_contrast(img_bgr):
    """CLAHE on the luminance channel: boosts contrast of dark, faded archive photos."""
    import cv2
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def contact_sheet(paths, cols=8, size=96):
    """Grid of face crops for visual inspection."""
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, max(rows, 1) * size), "white")
    for k, p in enumerate(paths):
        img = Image.open(p).convert("RGB").resize((size, size))
        sheet.paste(img, ((k % cols) * size, (k // cols) * size))
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pairs", help="sample face pairs for manual annotation")
    p.add_argument("--ref", default="results/arcface", help="results folder used to choose the pairs")
    p.add_argument("--out", default="results/annotation")
    p.add_argument("--n", type=int, default=200, help="approximate number of pairs")
    p.add_argument("--anchors", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-degenerate", action="store_true", help="ignore faces flagged by the degenerate command")
    p.add_argument("--degenerate-from", default=None,
                   help="results folder whose faces_degenerate.csv to use (default: each model's own)")
    p.set_defaults(func=make_pairs)

    p = sub.add_parser("evaluate", help="evaluate models on the annotated pairs")
    p.add_argument("--pairs", default="results/annotation/pairs.csv")
    p.add_argument("--models", nargs="+", default=["results/arcface"])
    p.add_argument("--drop-degenerate", action="store_true", help="ignore faces flagged by the degenerate command")
    p.add_argument("--degenerate-from", default=None,
                   help="results folder whose faces_degenerate.csv to use (default: each model's own)")
    p.set_defaults(func=evaluate)

    p = sub.add_parser("sameimage", help="false-match rate on same-photo pairs (no annotation needed)")
    p.add_argument("--models", nargs="+", default=["results/arcface"])
    p.add_argument("--drop-degenerate", action="store_true", help="ignore faces flagged by the degenerate command")
    p.add_argument("--degenerate-from", default=None,
                   help="results folder whose faces_degenerate.csv to use (default: each model's own)")
    p.set_defaults(func=same_image_check)

    p = sub.add_parser("inspect", help="diagnose collapsed embeddings and duplicate detections")
    p.add_argument("--model", default="results/arcface")
    p.add_argument("--n", type=int, default=30, help="number of worst pairs to export")
    p.set_defaults(func=inspect)

    p = sub.add_parser("quality", help="error rate vs. face size and embedding norm")
    p.add_argument("--model", default="results/arcface")
    p.set_defaults(func=quality)

    p = sub.add_parser("degenerate", help="find faces whose embeddings collapse to one direction")
    p.add_argument("--model", default="results/arcface")
    p.add_argument("--model-name", default="ArcFace", help="DeepFace model used for --reembed")
    p.add_argument("--radius", type=float, default=0.3)
    p.add_argument("--reembed", type=int, default=50, help="re-embed N degenerate crops directly (0 = skip)")
    p.set_defaults(func=degenerate)

    args = parser.parse_args()
    global DEGENERATE_FROM
    DEGENERATE_FROM = getattr(args, "degenerate_from", None)
    args.func(args)


if __name__ == "__main__":
    main()
