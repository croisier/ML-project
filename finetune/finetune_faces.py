"""
Fine-tune the face recognition model of the archive pipeline on a public,
labelled face dataset degraded to look like the 1996 CHC archive (CS-433).

The archive has no identity labels, so we cannot measure (nor train) on it
directly. Instead we take LFW (13k photos, 5.7k named people), degrade the face
crops with `degrade.py` (colour cast, underexposure, grain, B&W, small faces...),
and use it to
  1. measure how each degradation hurts the pretrained model (and when the
     embeddings "collapse", the problem found on the archive),
  2. train the model to be robust to these degradations,
  3. apply the trained model back to the archive faces.

Two ways of training the pretrained model (ArcFace or Facenet512 from DeepFace):
  * head:     keep the network frozen and train a residual adapter on top of its
              512-d embeddings (fast, runs on a laptop CPU);
  * backbone: unfreeze the last layers of the network itself and fine-tune them
              on degraded images (needs a GPU for the full dataset).
Both use the ArcFace (additive angular margin) loss over the training identities.

Typical run:
    python finetune/finetune_faces.py prepare  --lfw data/lfw
    python finetune/finetune_faces.py embed    --model ArcFace
    python finetune/finetune_faces.py train    --model ArcFace --mode head
    python finetune/finetune_faces.py embed    --model ArcFace --adapter      # embeddings through the adapter
    python finetune/finetune_faces.py evaluate --model ArcFace
    python finetune/finetune_faces.py apply    --model ArcFace --archive results/arcface

Identities are split into train / val / test, so the model is always evaluated
on people it has never seen. Everything is seeded.
"""

import argparse
import json
import os
import tarfile
import zlib
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# DeepFace models are built with tf_keras (Keras 2). If TensorFlow is imported before
# DeepFace sets this, tf.keras resolves to Keras 3 and the two get mixed.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import pandas as pd

import degrade

DATA = Path("data")
CROP_SIZE = 160  # stored face crops (Facenet512 input size; resized to 112 for ArcFace)
NORMALIZATION = {"ArcFace": "ArcFace", "Facenet512": "Facenet", "Facenet": "Facenet"}
EVAL_SEVERITIES = (0.25, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------------------
# Paths and small helpers
# ---------------------------------------------------------------------------
def faces_dir():
    return DATA / "lfw_faces"


def emb_dir(model, tag):
    return DATA / "emb" / model / tag


def cond_name(cond, sev, view=None):
    name = f"{cond}@{sev:.2f}"
    return f"{name}#{view}" if view is not None else name


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def load_meta():
    return pd.read_csv(faces_dir() / "meta.csv")


def seeded_rng(*keys):
    """Deterministic RNG per (image, condition) so degradations are reproducible
    (crc32 instead of hash(), which changes between Python runs)."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, keys)).encode()))


# ---------------------------------------------------------------------------
# 1) prepare: detect + align faces exactly like the archive pipeline
# ---------------------------------------------------------------------------
def prepare(args):
    import functools
    import time
    from deepface import DeepFace
    from deepface.modules import preprocessing

    if args.no_upscale:
        # RetinaFace upsamples every image to 1024 px before detection. LFW photos are
        # 250 px with ~110 px faces, so this only costs time (4x slower, same faces).
        from retinaface import RetinaFace as rf
        rf.detect_faces = functools.partial(rf.detect_faces, allow_upscaling=False)

    root = Path(args.lfw)
    if root.suffix in {".tgz", ".gz"}:
        target = DATA / "lfw"
        if not target.exists():
            print(f"Extracting {root} ...")
            with tarfile.open(root) as tar:
                try:
                    tar.extractall(DATA, filter="data")
                except TypeError:  # Python < 3.11.4
                    tar.extractall(DATA)
        root = target
    people = sorted(p for p in root.iterdir() if p.is_dir())
    if args.limit_ids:
        people = people[: args.limit_ids]

    out = faces_dir()
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.csv"  # one line per processed photo: the step can be resumed
    done = set(pd.read_csv(progress)["identity"]) if progress.exists() else set()
    rng = np.random.default_rng(args.seed)
    start = time.time()
    for k, person in enumerate(people):
        photos = sorted(person.glob("*.jpg"))
        # At most max_per_id photos per person (a few people have hundreds); same draw on every run
        pick = rng.permutation(len(photos))[: args.max_per_id]
        if person.name in done:
            continue
        rows = []
        for img_path in [photos[i] for i in sorted(pick)]:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            # Same detector / alignment as face_pipeline.py (RetinaFace, align=True)
            faces = DeepFace.extract_faces(img, detector_backend=args.detector, align=True,
                                           enforce_detection=False, color_face="bgr", normalize_face=False)
            h, w = img.shape[:2]
            # LFW photos are centred on the labelled person: keep the detected face closest to the centre
            best, best_d = None, np.inf
            for f in faces:
                a = f["facial_area"]
                if (f.get("confidence") or 0) < 0.5 or a["w"] >= w - 1:
                    continue
                d = np.hypot(a["x"] + a["w"] / 2 - w / 2, a["y"] + a["h"] / 2 - h / 2)
                if d < best_d:
                    best, best_d = f, d
            if best is not None:
                face, detected, conf = np.asarray(best["face"]), True, best.get("confidence", 0)
            else:  # fallback: central crop (LFW faces are centred and ~110 px)
                face, detected, conf = img[h // 2 - 60: h // 2 + 60, w // 2 - 55: w // 2 + 55], False, 0.0
            # resize_image pads to a square like DeepFace does; it expects (and returns) values in [0, 1]
            face = np.clip(face, 0, 255).astype(np.float32) / 255.0
            crop = np.clip(preprocessing.resize_image(face, (CROP_SIZE, CROP_SIZE))[0] * 255, 0, 255).round().astype(np.uint8)
            rel = Path(person.name) / img_path.name
            (out / person.name).mkdir(exist_ok=True)
            cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
            rows.append({"path": str(rel), "identity": person.name, "detected": detected, "confidence": conf})
        pd.DataFrame(rows, columns=["path", "identity", "detected", "confidence"]).to_csv(
            progress, mode="a", header=not progress.exists(), index=False)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(people)} people processed")
        if args.time_budget and time.time() - start > args.time_budget:
            print(f"Time budget reached after {k + 1}/{len(people)} people: run the same command again to resume")
            return

    meta = pd.read_csv(progress)
    meta = assign_splits(meta, args.seed, args.max_eval_per_id)
    meta.to_csv(out / "meta.csv", index=False)
    print(f"Done: {len(meta)} faces of {meta['identity'].nunique()} people "
          f"({(~meta['detected']).mean():.1%} without detection, central crop used)")
    print(meta.groupby("split")["identity"].agg(["count", "nunique"]).rename(
        columns={"count": "faces", "nunique": "people"}).to_string())


def assign_splits(meta, seed, max_eval_per_id):
    """Split by identity: people with 2+ photos -> 70/15/15 train/val/test,
    people with a single photo -> train (useful as extra classes).

    In val/test at most `max_eval_per_id` photos per person are kept for
    evaluation (`eval` column), so that a few very frequent people (G. W. Bush
    has 530 photos) do not dominate the pairs.
    """
    rng = np.random.default_rng(seed)
    counts = meta["identity"].value_counts()
    multi = np.array(sorted(counts[counts >= 2].index))
    rng.shuffle(multi)
    n_val = n_test = int(round(0.15 * len(multi)))
    split = {p: "test" for p in multi[:n_test]}
    split.update({p: "val" for p in multi[n_test:n_test + n_val]})
    meta["split"] = meta["identity"].map(split).fillna("train")
    meta["eval"] = False
    for _, idx in meta[meta["split"] != "train"].groupby("identity").groups.items():
        idx = np.array(sorted(idx))
        keep = rng.choice(idx, size=min(max_eval_per_id, len(idx)), replace=False)
        meta.loc[keep, "eval"] = True
    return meta


# ---------------------------------------------------------------------------
# 2) embed: run the (optionally fine-tuned) model on degraded crops
# ---------------------------------------------------------------------------
def load_backbone(model_name, weights=None):
    from deepface import DeepFace
    client = DeepFace.build_model(model_name)
    if weights:
        client.model.load_weights(weights)
        print(f"Loaded fine-tuned backbone weights {weights}")
    return client


def preprocess(crops_bgr, client, model_name):
    """Same steps as DeepFace.represent: BGR face in [0,1] -> pad/resize -> model normalisation."""
    from deepface.modules import preprocessing
    ts = client.input_shape
    out = []
    for c in crops_bgr:
        img = c.astype(np.float32) / 255.0
        img = preprocessing.resize_image(img, (ts[1], ts[0]))
        img = preprocessing.normalize_input(img, NORMALIZATION.get(model_name, "base"))
        out.append(img[0])
    return np.stack(out).astype(np.float32)


def embed_crops(crops, client, model_name, batch=64):
    embs = []
    for i in range(0, len(crops), batch):
        x = preprocess(crops[i:i + batch], client, model_name)
        embs.append(np.asarray(client.model(x, training=False)))
    return np.concatenate(embs) if embs else np.zeros((0, 512), np.float32)


def read_crops(paths):
    return [cv2.imread(str(faces_dir() / p)) for p in paths]


def embed(args):
    meta = load_meta()
    tag = args.tag or ("adapter" if args.adapter else ("backbone" if args.weights else "raw"))
    out = emb_dir(args.model, tag)
    out.mkdir(parents=True, exist_ok=True)

    if args.adapter:
        # The adapter sits on top of the frozen network: reuse the raw embeddings
        adapter = load_adapter(args.model)
        raw = emb_dir(args.model, "raw")
        for split in args.splits:
            if not (raw / split).exists():
                continue
            (out / split).mkdir(exist_ok=True)
            np.save(out / split / "rows.npy", np.load(raw / split / "rows.npy"))
            for f in sorted((raw / split).glob("*@*.npy")):
                z = adapter.predict(l2n(np.load(f)), batch_size=4096, verbose=0)
                np.save(out / split / f.name, z.astype(np.float32))
            print(f"[adapter] {split}: {len(list((raw / split).glob('*@*.npy')))} conditions")
        return

    client = load_backbone(args.model, args.weights)

    jobs = []
    if "train" in args.splits:
        rows = meta.index[meta["split"] == "train"].to_numpy()
        jobs.append(("train", rows, [("clean", 0.0, None)] + [("film1996", 1.0, v) for v in range(args.train_views)]))
    for split in ["val", "test"]:
        if split in args.splits:
            rows = meta.index[(meta["split"] == split) & meta["eval"]].to_numpy()
            conds = degrade.conditions(EVAL_SEVERITIES) if split == "test" or args.all_val else \
                [("clean", 0.0), ("film1996", 0.5), ("film1996", 1.0)]
            jobs.append((split, rows, [(c, s, None) for c, s in conds]))

    for split, rows, conds in jobs:
        (out / split).mkdir(exist_ok=True)
        np.save(out / split / "rows.npy", rows)
        clean = read_crops(meta.loc[rows, "path"])
        for cond, sev, view in conds:
            f = out / split / f"{cond_name(cond, sev, view)}.npy"
            if f.exists() and not args.overwrite:
                continue
            crops = [degrade.apply(c, cond, sev, seeded_rng(args.seed, r, cond, sev, view))
                     for c, r in zip(clean, rows)]
            e = embed_crops(crops, client, args.model)
            np.save(f, e.astype(np.float32))
            print(f"[{tag}] {split} {cond_name(cond, sev, view)}: {len(e)} faces")


# ---------------------------------------------------------------------------
# 3) train: ArcFace-loss fine-tuning (head adapter or backbone layers)
# ---------------------------------------------------------------------------
def arcface_layer(keras, tf, n_classes, s, m, init=None):
    class ArcMargin(keras.layers.Layer):
        """Additive angular margin (ArcFace, Deng et al. 2019): logit_y = s*cos(theta_y + m)."""

        def build(self, input_shape):
            dim = input_shape[0][-1]
            self.W = self.add_weight(name="W", shape=(dim, n_classes),
                                     initializer=keras.initializers.Constant(init) if init is not None else "glorot_uniform")

        def call(self, inputs):
            x, y = inputs
            cos = tf.matmul(tf.nn.l2_normalize(x, 1), tf.nn.l2_normalize(self.W, 0))
            cos = tf.clip_by_value(cos, -1 + 1e-7, 1 - 1e-7)
            target = tf.cos(tf.acos(cos) + m)
            onehot = tf.one_hot(tf.cast(tf.reshape(y, [-1]), tf.int32), n_classes)
            return s * (onehot * target + (1 - onehot) * cos)
    return ArcMargin()


def build_adapter(keras, dim=512, hidden=1024, l2=1e-4):
    """Residual MLP on top of the frozen embedding, initialised to the identity map."""
    inp = keras.Input((dim,), name="embedding")
    h = keras.layers.Dense(hidden, activation="relu", kernel_regularizer=keras.regularizers.l2(l2))(inp)
    h = keras.layers.Dropout(0.1)(h)
    d = keras.layers.Dense(dim, kernel_initializer="zeros", kernel_regularizer=keras.regularizers.l2(l2))(h)
    return keras.Model(inp, keras.layers.Add()([inp, d]), name="adapter")


def adapter_path(model):
    return DATA / "models" / f"{model}_adapter.weights.h5"


def load_adapter(model):
    import tf_keras as keras
    a = build_adapter(keras)
    a.load_weights(str(adapter_path(model)))
    return a


class ValAUC:
    """Verification AUC on validation people under strong degradation, for model selection."""

    def __init__(self, embs, ids, seed=0):
        self.embs, self.pairs = embs, make_pairs(ids, seed)

    def __call__(self, transform):
        from sklearn.metrics import roc_auc_score
        aucs = []
        for e in self.embs:
            z = l2n(transform(e))
            a, b, y = self.pairs
            aucs.append(roc_auc_score(y, np.sum(z[a] * z[b], 1)))
        return float(np.mean(aucs))


def train(args):
    import tensorflow as tf
    import tf_keras as keras
    tf.keras.utils.set_random_seed(args.seed)
    meta = load_meta()
    (DATA / "models").mkdir(parents=True, exist_ok=True)

    # Validation: people never seen in training, clean + strongly degraded
    raw = emb_dir(args.model, "raw")
    vrows = np.load(raw / "val" / "rows.npy")
    vids = meta.loc[vrows, "identity"].to_numpy()
    val_embs = [l2n(np.load(raw / "val" / f"{cond_name(c, s)}.npy")) for c, s in [("clean", 0.0), ("film1996", 1.0)]]
    val_auc = ValAUC(val_embs, vids, args.seed)
    print(f"Validation AUC before training (raw embeddings): {val_auc(lambda e: e):.4f}")

    if args.mode == "head":
        rows = np.load(raw / "train" / "rows.npy")
        files = sorted((raw / "train").glob("*@*.npy"))
        X = np.concatenate([l2n(np.load(f)) for f in files])
        ids = np.tile(meta.loc[rows, "identity"].to_numpy(), len(files))
        classes, y = np.unique(ids, return_inverse=True)
        print(f"Training adapter on {len(X)} embeddings ({len(files)} views) of {len(classes)} people")

        # Initialise class centres with the mean clean embedding of each person (faster, stable)
        centres = l2n(np.stack([X[y == c].mean(0) for c in range(len(classes))])).T
        adapter = build_adapter(keras)
        x_in, y_in = keras.Input((512,)), keras.Input((1,), dtype="int32")
        logits = arcface_layer(keras, tf, len(classes), args.scale, args.margin, centres)([adapter(x_in), y_in])
        model = keras.Model([x_in, y_in], logits)
        model.compile(keras.optimizers.Adam(args.lr),
                      keras.losses.SparseCategoricalCrossentropy(from_logits=True))

        best, best_w, stale = -1, None, 0
        for epoch in range(args.epochs):
            h = model.fit([X, y], y, batch_size=args.batch, epochs=1, shuffle=True, verbose=0)
            auc = val_auc(lambda e: adapter.predict(e, batch_size=4096, verbose=0))
            print(f"epoch {epoch + 1:>2}  loss {h.history['loss'][0]:.3f}  val AUC {auc:.4f}")
            if auc > best:
                best, best_w, stale = auc, adapter.get_weights(), 0
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping")
                    break
        adapter.set_weights(best_w)
        adapter.save_weights(str(adapter_path(args.model)))
        out = adapter_path(args.model)

    else:  # backbone fine-tuning on degraded images
        client = load_backbone(args.model)
        net = client.model
        for layer in net.layers:
            layer.trainable = False
        trainable = [l for l in net.layers if l.weights][-args.unfreeze:]
        for layer in trainable:
            if not isinstance(layer, keras.layers.BatchNormalization):  # keep BN statistics frozen
                layer.trainable = True
        tr = meta[meta["split"] == "train"].reset_index(drop=True)
        classes, y_all = np.unique(tr["identity"], return_inverse=True)
        crops = read_crops(tr["path"])
        print(f"Fine-tuning the last {args.unfreeze} weighted layers of {args.model} "
              f"on {len(crops)} crops of {len(classes)} people")

        clean_emb = l2n(embed_crops(crops, client, args.model))
        centres = l2n(np.stack([clean_emb[y_all == c].mean(0) for c in range(len(classes))])).T
        img_in, y_in = keras.Input(net.input_shape[1:]), keras.Input((1,), dtype="int32")
        logits = arcface_layer(keras, tf, len(classes), args.scale, args.margin, centres)([net(img_in), y_in])
        model = keras.Model([img_in, y_in], logits)
        model.compile(keras.optimizers.Adam(args.lr),
                      keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        val_rows = np.load(raw / "val" / "rows.npy")
        val_crops = read_crops(meta.loc[val_rows, "path"])
        val_film = [degrade.apply(c, "film1996", 1.0, seeded_rng(args.seed, r, "film1996", 1.0, None))
                    for c, r in zip(val_crops, val_rows)]

        rng = np.random.default_rng(args.seed)
        best, out, stale = -1, DATA / "models" / f"{args.model}_backbone.weights.h5", 0
        for epoch in range(args.epochs):
            order = rng.permutation(len(crops))
            losses = []
            for i in range(0, len(order), args.batch):
                b = order[i:i + args.batch]
                # Data augmentation: 75% of the faces get a random "1996 film" degradation
                imgs = [degrade.apply(crops[j], "film1996", 1.0, rng) if rng.random() < 0.75 else crops[j] for j in b]
                xb = preprocess(imgs, client, args.model)
                losses.append(model.train_on_batch([xb, y_all[b]], y_all[b]))
            embs = [l2n(embed_crops(val_crops, client, args.model)), l2n(embed_crops(val_film, client, args.model))]
            auc = ValAUC(embs, meta.loc[val_rows, "identity"].to_numpy(), args.seed)(lambda e: e)
            print(f"epoch {epoch + 1:>2}  loss {np.mean(losses):.3f}  val AUC {auc:.4f}")
            if auc > best:
                best, stale = auc, 0
                net.save_weights(str(out))
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping")
                    break
    json.dump(vars(args) | {"best_val_auc": best}, open(str(out) + ".json", "w"), indent=2, default=str)
    print(f"Best validation AUC {best:.4f}; saved to {out}")


# ---------------------------------------------------------------------------
# 4) evaluate: verification, collapse and clustering on unseen people
# ---------------------------------------------------------------------------
def make_pairs(ids, seed, neg_per_pos=1):
    """All same-person pairs + as many random different-person pairs."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    a, b = [], []
    for p in np.unique(ids):
        idx = np.where(ids == p)[0]
        i, j = np.triu_indices(len(idx), 1)
        a.append(idx[i]), b.append(idx[j])
    pa, pb = np.concatenate(a), np.concatenate(b)
    n = len(pa) * neg_per_pos
    na, nb = rng.integers(len(ids), size=3 * n), rng.integers(len(ids), size=3 * n)
    keep = ids[na] != ids[nb]
    na, nb = na[keep][:n], nb[keep][:n]
    return (np.concatenate([pa, na]), np.concatenate([pb, nb]),
            np.concatenate([np.ones(len(pa)), np.zeros(len(na))]))


def tar_at_far(y, score, far):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[np.searchsorted(fpr, far, side="right") - 1])


def collapse_rate(raw, hub, radius=0.3):
    """Fraction of faces whose embedding points to the 'hub' direction
    (same criterion as `evaluate_faces.py degenerate`)."""
    return float(np.mean(1 - l2n(raw) @ hub < radius))


def pairwise_prf(true, pred):
    """Pairwise precision / recall / F1 of a clustering."""
    from sklearn.metrics.cluster import pair_confusion_matrix
    (tn, fp), (fn, tp) = pair_confusion_matrix(true, pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def cluster(z, thr):
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=thr).fit_predict(z)


def methods_for(model):
    """Embedding variants to compare (only those that have been computed)."""
    base = DATA / "emb" / model
    raw = base / "raw"
    mu = l2n(np.concatenate([np.load(f) for f in sorted((raw / "train").glob("*@*.npy"))])).mean(0) \
        if (raw / "train").exists() else None
    out = {"raw": (raw, lambda e: e)}
    if mu is not None:
        out["centered"] = (raw, lambda e, mu=mu: l2n(e) - mu)
    for tag in ["adapter", "backbone"]:
        if (base / tag / "test").exists():
            out[tag] = (base / tag, lambda e: e)
    return out


def evaluate(args):
    from sklearn.metrics import roc_auc_score
    meta = load_meta()
    out = DATA / "results_lfw" / args.model
    out.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for name, (folder, tf_) in methods_for(args.model).items():
        trows = np.load(folder / "test" / "rows.npy")
        vrows = np.load(folder / "val" / "rows.npy")
        tids, vids = meta.loc[trows, "identity"].to_numpy(), meta.loc[vrows, "identity"].to_numpy()
        pa, pb, py = make_pairs(tids, args.seed)

        # Clustering threshold chosen on validation people (never on test)
        vz = [l2n(tf_(np.load(f))) for f in sorted((folder / "val").glob("*@*.npy"))
              if f.stem in {"clean@0.00", "film1996@0.50", "film1996@1.00"}]
        grid = np.round(np.arange(0.2, 0.85, 0.05), 2)
        f1 = [np.mean([pairwise_prf(vids, cluster(z, t))[2] for z in vz]) for t in grid]
        thr = float(grid[int(np.argmax(f1))])

        # Collapse "hub" fixed per method: mean direction of the 20% highest-norm test faces
        allraw = np.concatenate([tf_(np.load(folder / "test" / f"{cond_name(c, s)}.npy"))
                                 for c, s in degrade.conditions(EVAL_SEVERITIES)])
        norms = np.linalg.norm(allraw, axis=1)
        hub = l2n(l2n(allraw)[norms >= np.percentile(norms, 80)].mean(0, keepdims=True))[0]

        for cond, sev in degrade.conditions(EVAL_SEVERITIES):
            e = tf_(np.load(folder / "test" / f"{cond_name(cond, sev)}.npy"))
            z = l2n(e)
            score = np.sum(z[pa] * z[pb], 1)
            p, r, f = pairwise_prf(tids, cluster(z, thr))
            rows_out.append({"method": name, "degradation": cond, "severity": sev,
                             "AUC": roc_auc_score(py, score), "TAR@FAR1%": tar_at_far(py, score, 0.01),
                             "TAR@FAR0.1%": tar_at_far(py, score, 0.001),
                             "collapse": collapse_rate(e, hub), "clust_threshold": thr,
                             "clust_P": p, "clust_R": r, "clust_F1": f})
        print(f"{name}: done ({len(trows)} test faces of {len(set(tids))} unseen people, threshold {thr})")

    res = pd.DataFrame(rows_out)
    res.to_csv(out / "metrics.csv", index=False)
    summary = res[res["degradation"].isin(["clean", "film1996"])].pivot_table(
        index=["degradation", "severity"], columns="method", values=["AUC", "TAR@FAR1%", "clust_F1", "collapse"])
    print("\n" + summary.round(3).to_string())
    print("\nMean over all degradations and severities:")
    print(res[res["degradation"] != "clean"].groupby("method")[["AUC", "TAR@FAR1%", "clust_F1", "collapse"]]
          .mean().round(3).to_string())
    plot_curves(res, out)
    print(f"\nSaved {out / 'metrics.csv'} and plots in {out}")


def plot_curves(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    degs = [d for d in res["degradation"].unique() if d != "clean"]
    for metric in ["AUC", "TAR@FAR1%", "collapse", "clust_F1"]:
        fig, axes = plt.subplots(2, (len(degs) + 1) // 2, figsize=(3 * ((len(degs) + 1) // 2), 5.5),
                                 sharey=True, squeeze=False)
        for ax, d in zip(axes.flat, degs):
            for m, g in res.groupby("method"):
                clean = g[g["degradation"] == "clean"][metric].iloc[0]
                gd = g[g["degradation"] == d].sort_values("severity")
                ax.plot([0] + gd["severity"].tolist(), [clean] + gd[metric].tolist(), marker="o", ms=3, label=m)
            ax.set_title(d, fontsize=9)
            ax.set_xlabel("severity", fontsize=8)
            ax.grid(alpha=0.3)
        for ax in axes.flat[len(degs):]:
            ax.axis("off")
        axes[0, 0].set_ylabel(metric)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"{metric} on unseen LFW people vs. degradation severity")
        fig.tight_layout()
        fig.savefig(out / f"{metric.replace('%', 'pct').replace('@', '_at_')}.png", dpi=160)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 5) apply: transform the archive embeddings with the trained adapter
# ---------------------------------------------------------------------------
def apply(args):
    """Write <archive>_adapted/ with the same files as face_pipeline.py extract,
    so that `face_pipeline.py cluster` and `evaluate_faces.py` work unchanged."""
    src = Path(args.archive)
    dst = Path(args.out or f"{src}_adapted")
    dst.mkdir(parents=True, exist_ok=True)
    e = np.load(src / "embeddings.npy")
    adapter = load_adapter(args.model)
    np.save(dst / "embeddings.npy", adapter.predict(l2n(e), batch_size=1024, verbose=0).astype(np.float32))
    for f in ["faces.csv", "faces_per_image.csv"]:
        if (src / f).exists():
            (dst / f).write_bytes((src / f).read_bytes())
    if not (dst / "crops").exists():
        (dst / "crops").symlink_to((src / "crops").resolve(), target_is_directory=True)
    print(f"Adapted embeddings of {len(e)} archive faces written to {dst}")
    print(f"Next: python face_pipeline.py cluster --out {dst} --drop-degenerate --degenerate-from results/arcface")


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data", help="working folder (git-ignored)")
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="detect/align LFW faces and split people into train/val/test")
    p.add_argument("--lfw", default="data/lfw", help="extracted LFW folder (one sub-folder per person) or lfw.tgz")
    p.add_argument("--detector", default="retinaface")
    p.add_argument("--limit-ids", type=int, default=0, help="only the first N people (quick test)")
    p.add_argument("--max-per-id", type=int, default=10, help="at most N photos per person")
    p.add_argument("--no-upscale", action=argparse.BooleanOptionalAction, default=True,
                   help="disable RetinaFace's upsampling to 1024 px (LFW photos are small)")
    p.add_argument("--time-budget", type=float, default=0, help="stop after N seconds (resume later)")
    p.add_argument("--max-eval-per-id", type=int, default=20)
    p.set_defaults(func=prepare)

    p = sub.add_parser("embed", help="compute embeddings of clean and degraded crops")
    p.add_argument("--model", default="ArcFace")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--train-views", type=int, default=4, help="random 1996-film views per training face")
    p.add_argument("--all-val", action="store_true", help="all degradations on val too (slower)")
    p.add_argument("--adapter", action="store_true", help="pass embeddings through the trained adapter")
    p.add_argument("--weights", default=None, help="fine-tuned backbone weights")
    p.add_argument("--tag", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=embed)

    p = sub.add_parser("train", help="fine-tune with the ArcFace loss")
    p.add_argument("--model", default="ArcFace")
    p.add_argument("--mode", choices=["head", "backbone"], default="head")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--scale", type=float, default=30.0, help="ArcFace scale s")
    p.add_argument("--margin", type=float, default=0.3, help="ArcFace angular margin m (radians)")
    p.add_argument("--unfreeze", type=int, default=10, help="backbone mode: number of last weighted layers to train")
    p.set_defaults(func=train)

    p = sub.add_parser("evaluate", help="metrics on unseen people for every degradation")
    p.add_argument("--model", default="ArcFace")
    p.set_defaults(func=evaluate)

    p = sub.add_parser("apply", help="apply the trained adapter to archive embeddings")
    p.add_argument("--model", default="ArcFace")
    p.add_argument("--archive", default="results/arcface")
    p.add_argument("--out", default=None)
    p.set_defaults(func=apply)

    args = parser.parse_args()
    DATA = Path(args.data)
    args.func(args)


if __name__ == "__main__":
    main()
