"""
Compare face clustering on the CHC archive before / after the adapter trained on LFW.

The archive has no identity labels, so we use the one thing we know for sure:
two faces detected in the same photo are two different people. For each
clustering threshold we measure

  * merged     - % of faces that end up in a cluster with 2+ faces
                 (how much the clustering finds the same person again);
  * impossible - % of faces in a cluster that contains two faces of the same
                 photo (clusters that are certainly wrong);
  * same-photo false match - % of same-photo face pairs closer than the threshold.

A better embedding merges more faces for the same rate of impossible clusters,
so we compare the two curves "merged vs impossible" over a range of thresholds,
and also report both methods at the threshold chosen on LFW validation people.

Clustering is the same as `face_pipeline.py cluster`: agglomerative, cosine
distance, average linkage, same quality filter (--drop-degenerate).

    python finetune/compare_archive.py --model Facenet512 \
        --raw results/facenet512 --drop-degenerate --degenerate-from results/arcface
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

GRID = np.round(np.arange(0.20, 0.81, 0.05), 2)


def load(folder, keep_ids):
    meta = pd.read_csv(Path(folder) / "faces.csv")
    emb = np.load(Path(folder) / "embeddings.npy").astype(np.float64)
    keep = meta["face_id"].isin(keep_ids).to_numpy()
    emb = emb[keep] / np.linalg.norm(emb[keep], axis=1, keepdims=True)
    return meta[keep].reset_index(drop=True), emb


def same_photo_pairs(meta):
    a, b = [], []
    for _, idx in meta.groupby("image").groups.items():
        idx = np.asarray(idx)
        i, j = np.triu_indices(len(idx), 1)
        a.append(idx[i]), b.append(idx[j])
    return (np.concatenate(a), np.concatenate(b)) if a else (np.array([], int), np.array([], int))


def scores(meta, labels):
    """merged / impossible / number of multi-face clusters / clusters spanning several rolls."""
    df = meta.assign(cluster=labels)
    sizes = df["cluster"].value_counts()
    multi = sizes[sizes >= 2].index
    in_multi = df["cluster"].isin(multi)
    dup = df.groupby("cluster")["image"].apply(lambda s: s.duplicated().any())
    impossible = df["cluster"].isin(dup[dup].index)
    rolls = df[in_multi].groupby("cluster")["session"].nunique()
    return {"merged_%": 100 * in_multi.mean(), "impossible_%": 100 * impossible.mean(),
            "clusters_2plus": int(len(multi)), "impossible_clusters": int(dup.sum()),
            "clusters_several_rolls": int((rolls >= 2).sum()), "largest": int(sizes.iloc[0])}


def exact_cut(tree, meta, budget):
    """Largest merge height in [0.20, 0.80] with at most `budget` % of faces in impossible clusters.

    Exact (searched over all merge heights of the dendrogram, not interpolated on the grid):
    once a cluster contains two faces of one photo, every larger cluster does too, so the
    impossible share only grows with the threshold and a binary search is valid.
    """
    ts = np.unique(np.r_[0.2, tree[(tree[:, 2] > 0.2) & (tree[:, 2] < 0.8), 2], 0.8])
    lo, hi = -1, len(ts)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if scores(meta, fcluster(tree, t=ts[mid], criterion="distance"))["impossible_%"] <= budget:
            lo = mid
        else:
            hi = mid
    if lo < 0:
        return None
    return {"threshold": float(ts[lo]), **scores(meta, fcluster(tree, t=ts[lo], criterion="distance"))}


def lfw_threshold(model, method, data):
    f = Path(data) / "results_lfw" / model / "metrics.csv"
    if not f.exists():
        return None
    m = pd.read_csv(f)
    t = m.loc[m["method"] == method, "clust_threshold"]
    return float(t.iloc[0]) if len(t) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Facenet512", help="ArcFace or Facenet512 (for the LFW thresholds)")
    parser.add_argument("--raw", default="results/facenet512", help="face_pipeline.py extract output")
    parser.add_argument("--adapted", default=None, help="finetune_faces.py apply output (default: <raw>_adapted)")
    parser.add_argument("--drop-degenerate", action="store_true", help="same quality filter as the cluster command")
    parser.add_argument("--degenerate-from", default=None, help="folder with faces_degenerate.csv (default: --raw)")
    parser.add_argument("--min-size", type=int, default=0, help="drop faces smaller than this (px), as in cluster")
    parser.add_argument("--data", default="data", help="folder with results_lfw/ (for the LFW thresholds)")
    parser.add_argument("--out", default=None, help="output folder (default: <raw>_comparison)")
    args = parser.parse_args()

    raw = Path(args.raw)
    adapted = Path(args.adapted or f"{raw}_adapted")
    out = Path(args.out or f"{raw}_comparison")
    out.mkdir(parents=True, exist_ok=True)

    # Same faces for both methods: same quality filter as face_pipeline.py cluster
    meta = pd.read_csv(raw / "faces.csv")
    keep = np.minimum(meta["w"], meta["h"]) >= args.min_size
    if args.drop_degenerate:
        flags = pd.read_csv(Path(args.degenerate_from or raw) / "faces_degenerate.csv", usecols=["face_id", "degenerate"])
        keep &= ~meta["face_id"].isin(set(flags.loc[flags["degenerate"], "face_id"]))
    keep_ids = set(meta.loc[keep, "face_id"])
    ref_order = list(meta.loc[keep, "face_id"])
    print(f"{len(keep_ids)} / {len(meta)} faces kept after quality filtering, "
          f"from {meta.loc[keep, 'image'].nunique()} photos")

    rows, chosen, exact = [], [], []
    for method, folder in [("raw", raw), ("adapter", adapted)]:
        m, emb = load(folder, keep_ids)
        # Same faces in the same order in both folders (apply copies faces.csv)
        assert list(m["face_id"]) == ref_order, f"{folder}/faces.csv differs from {raw}/faces.csv"
        tree = linkage(pdist(emb, "cosine"), method="average")
        pa, pb = same_photo_pairs(m)
        d_same = 1 - np.sum(emb[pa] * emb[pb], axis=1)
        for t in GRID:
            labels = fcluster(tree, t=t, criterion="distance")
            rows.append({"method": method, "threshold": t, **scores(m, labels),
                         "same_photo_false_match_%": 100 * float(np.mean(d_same < t)) if len(d_same) else np.nan})
        for b in (0.1, 1, 5):
            cut = exact_cut(tree, m, b)
            if cut:
                exact.append({"method": method, "impossible_budget_%": b, **cut})
        t_lfw = lfw_threshold(args.model, method, args.data)
        if t_lfw is not None:
            labels = fcluster(tree, t=t_lfw, criterion="distance")
            chosen.append({"method": method, "threshold (LFW val)": t_lfw, **scores(m, labels),
                           "same_photo_false_match_%": 100 * float(np.mean(d_same < t_lfw)) if len(d_same) else np.nan})
        print(f"{method}: {len(m)} faces, {len(pa)} same-photo pairs")

    res = pd.DataFrame(rows)
    res.to_csv(out / "sweep.csv", index=False)
    cols = ["merged_%", "impossible_%", "same_photo_false_match_%", "clusters_2plus", "clusters_several_rolls"]
    print("\nThreshold sweep:")
    print(res.pivot_table(index="threshold", columns="method", values=cols[:3]).round(1).to_string())

    # Fair comparison independent of the threshold: merged faces at equal impossible-cluster rate
    print("\nFaces merged at a given rate of impossible clusters (interpolated over the sweep):")
    budget = [1, 2, 5, 10]
    eq = {}
    for method, g in res.groupby("method"):
        g = g.sort_values("impossible_%")
        eq[method] = [float(np.interp(b, g["impossible_%"], g["merged_%"], right=np.nan)) for b in budget]
    print(pd.DataFrame(eq, index=[f"impossible <= {b}%" for b in budget]).round(1).to_string())

    ex = pd.DataFrame(exact)
    ex.to_csv(out / "exact_cuts.csv", index=False)
    print("\nExact cuts (largest threshold with impossible <= budget, all merge heights searched):")
    print(ex.pivot_table(index="method", columns="impossible_budget_%", values="merged_%").round(1).to_string())

    if chosen:
        ch = pd.DataFrame(chosen)
        ch.to_csv(out / "at_lfw_threshold.csv", index=False)
        print("\nAt the threshold chosen on LFW validation people:")
        print(ch.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for method, g in res.groupby("method"):
        g = g.sort_values("threshold")
        ax.plot(g["impossible_%"], g["merged_%"], marker="o", ms=3, label=method)
        for _, r in g.iloc[::2].iterrows():
            ax.annotate(f"{r['threshold']:.2f}", (r["impossible_%"], r["merged_%"]), fontsize=6,
                        textcoords="offset points", xytext=(3, -8))
    ax.set_xlabel("faces in impossible clusters (%)  [lower is better]")
    ax.set_ylabel("faces merged with others (%)  [higher is better]")
    ax.set_title(f"CHC archive, {args.model}: clustering trade-off\n(labels = distance threshold)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=200)
    print(f"\nSaved {out / 'sweep.csv'}, {out / 'tradeoff.png'}")


if __name__ == "__main__":
    main()
