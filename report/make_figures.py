"""
Figures and numbers of the report, from the outputs of the pipeline.
Run from the repository root:

    python report/make_figures.py

Reads   data/results_lfw/<Model>/metrics.csv           (finetune_faces.py evaluate)
        results/<model>_comparison/sweep.csv           (compare_archive.py)
        results/<model>_comparison/at_lfw_threshold.csv
        results/arcface/faces_degenerate.csv           (evaluate_faces.py degenerate)
        results/<model>/faces.csv, embeddings.npy      (face_pipeline.py extract)
        results/<model>_comparison/exact_cuts.csv      (compare_archive.py, Table III)
Writes  report/figures/*.pdf, the LaTeX tables report/figures/table_*.tex
        and report/figures/numbers.txt (every number quoted in the report)
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Model = colour (validated categorical slots 1-2), method = line style + marker
COLOR = {"ArcFace": "#257de0", "Facenet512": "#f47230"}
STYLE = {"raw": dict(ls="--", marker="o", mfc="white"), "centered": dict(ls=":", marker="s", mfc="white"),
         "adapter": dict(ls="-", marker="o")}
LABEL = {"raw": "pretrained", "centered": "centered", "adapter": "+ adapter"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "lines.linewidth": 1.4, "lines.markersize": 3.5, "pdf.fonttype": 42})
COL = 3.4  # IEEE column width (inches)

lines = []


def note(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------------------
# LFW benchmark
# ---------------------------------------------------------------------------
lfw = pd.concat([pd.read_csv(f"data/results_lfw/{m}/metrics.csv").assign(model=m) for m in COLOR])

note("== Table 1: LFW, unseen test people (clustering F1 / TAR@FAR=1% / AUC)")
rows = []
for (m, meth), g in lfw.groupby(["model", "method"], sort=False):
    clean = g[g.degradation == "clean"].iloc[0]
    deg = g[g.degradation != "clean"]
    worst = g[(g.degradation == "film1996") & (g.severity == 1.0)].iloc[0]
    rows.append({"model": m, "method": meth,
                 "AUC clean": clean["AUC"], "F1 clean": clean["clust_F1"],
                 "F1 mean degraded": deg["clust_F1"].mean(), "AUC mean degraded": deg["AUC"].mean(),
                 "F1 film1996@1": worst["clust_F1"], "TAR@1% film1996@1": worst["TAR@FAR1%"],
                 "threshold": clean["clust_threshold"], "collapse max": g["collapse"].max()})
t1 = pd.DataFrame(rows)
note(t1.round(3).to_string(index=False))

note("\n== Clustering F1 per degradation at severity 1 (and 0.75)")
for sev in (0.75, 1.0):
    p = lfw[lfw.severity == sev].pivot_table(index="degradation", columns=["model", "method"], values="clust_F1")
    note(f"severity {sev}\n" + p.round(3).to_string())

# Table: clustering F1 per degradation at full severity, written as a LaTeX table (\input in the report)
names = {"clean": "none (clean)", "color_cast": "colour cast", "grayscale": "black \\& white", "fade": "faded",
         "jpeg": "JPEG", "underexpose": "underexposed", "blur": "blur", "grain": "film grain",
         "small_face": "small face (20 px)", "film1996": "random combination"}
cols = [("ArcFace", "raw"), ("ArcFace", "adapter"), ("Facenet512", "raw"), ("Facenet512", "adapter")]
tab = lfw[(lfw.severity == 1.0) | (lfw.degradation == "clean")].pivot_table(
    index="degradation", columns=["model", "method"], values="clust_F1")[cols].reindex(list(names))
tex = ["\\begin{tabular}{lcccc}", "\\toprule",
       "& \\multicolumn{2}{c}{ArcFace} & \\multicolumn{2}{c}{Facenet512} \\\\",
       "Degradation ($s=1$) & pretr. & + adapter & pretr. & + adapter \\\\", "\\midrule"]
for d, r in tab.iterrows():
    v = [f"{x:.2f}" for x in r.values]
    for a, b in ((0, 1), (2, 3)):  # bold the better method of each model
        i = a if r.values[a] > r.values[b] else b
        v[i] = f"\\textbf{{{v[i]}}}"
    tex.append(f"{names[d]} & " + " & ".join(v) + " \\\\" + (" \\midrule" if d == "clean" else ""))
tex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table_degradations.tex").write_text("\n".join(tex) + "\n")
note("\n== Table: F1 per degradation at severity 1 (table_degradations.tex)\n" + tab.round(3).to_string())

# Figure 2: F1 vs severity for the degradations that matter and two that do not
panels = ["small_face", "grain", "blur", "film1996", "color_cast", "grayscale"]
titles = {"small_face": "small face", "grain": "film grain", "blur": "blur", "film1996": "random combination",
          "color_cast": "colour cast", "grayscale": "black & white"}
fig, axes = plt.subplots(2, 3, figsize=(COL, 2.9), sharex=True, sharey=True)
for ax, d in zip(axes.flat, panels):
    for (m, meth), g in lfw[lfw.method.isin(["raw", "adapter"])].groupby(["model", "method"]):
        clean = g[g.degradation == "clean"]["clust_F1"].iloc[0]
        gd = g[g.degradation == d].sort_values("severity")
        ax.plot([0] + gd.severity.tolist(), [clean] + gd.clust_F1.tolist(), color=COLOR[m],
                label=f"{m} {LABEL[meth]}", mec=COLOR[m], **STYLE[meth])
    ax.set_title(titles[d])
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticks([0.25, 0.75], minor=True)
for ax in axes[1]:
    ax.set_xlabel("severity")
for ax in axes[:, 0]:
    ax.set_ylabel("clustering F1")
handles, labs = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False, handlelength=2.6, columnspacing=1.2)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4, rect=(0, 0.11, 1, 1))
fig.savefig(OUT / "lfw_f1_vs_severity.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Archive: collapsed embeddings
# ---------------------------------------------------------------------------
deg = pd.read_csv("results/arcface/faces_degenerate.csv")
size = deg[["w", "h"]].min(axis=1)
bins, labels = [0, 30, 40, 60, 80, np.inf], ["<30", "30-40", "40-60", "60-80", ">80"]
deg["size_bin"] = pd.cut(size, bins, labels=labels, right=False)
by_size = deg.groupby("size_bin", observed=False)["degenerate"].agg(["mean", "size"])
note("\n== Archive: collapsed ArcFace embeddings")
note(f"faces {len(deg)}, photos {deg.image.nunique()}, rolls {deg.session.nunique()}, "
     f"collapsed {deg.degenerate.sum()} ({100 * deg.degenerate.mean():.1f}%)")
note(f"face size quartiles (px): {np.percentile(size, [25, 50, 75]).round(0).tolist()}")
note("collapse rate by face size:\n" + by_size.round(3).to_string())
note("mean brightness / contrast / width, collapsed vs not:\n" +
     deg.groupby("degenerate")[["brightness", "contrast", "w"]].mean().round(1).to_string())

fig, ax = plt.subplots(figsize=(COL * 0.48, 2.5))
ax.bar(range(len(labels)), 100 * by_size["mean"], color=COLOR["ArcFace"], width=0.7)
for i, (r, n) in enumerate(zip(by_size["mean"], by_size["size"])):
    ax.text(i, 100 * r + 2, f"{100 * r:.0f}%", ha="center", va="bottom", fontsize=6)
ax.set_xticks(range(len(labels)), labels, fontsize=5)  # face counts per bin: numbers.txt
ax.set_xlabel("face size (px)")
ax.set_ylabel("collapsed faces (%)")
ax.set_ylim(0, 110)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.grid(axis="x", visible=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "archive_collapse_vs_size.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Archive: clustering trade-off before / after the adapter
# ---------------------------------------------------------------------------
note("\n== Table III: faces merged at a given rate of faces in impossible clusters (exact cuts, exact_cuts.csv)")
fig, ax = plt.subplots(figsize=(COL * 0.52, 2.5))
t3 = []
for m in COLOR:
    sw = pd.read_csv(f"results/{m.lower()}_comparison/sweep.csv")
    at = pd.read_csv(f"results/{m.lower()}_comparison/at_lfw_threshold.csv")
    # Exact cuts from compare_archive.py: largest threshold whose impossible share stays within the
    # budget, searched over all merge heights (not interpolated on the 0.05 grid of the sweep)
    ex = pd.read_csv(f"results/{m.lower()}_comparison/exact_cuts.csv")
    note(f"{m}\n" + ex[["method", "impossible_budget_%", "threshold", "impossible_%", "merged_%",
                        "largest"]].round(4).to_string(index=False))
    note(f"{m} at the LFW-validation threshold:\n" + at.round(2).to_string(index=False))
    for meth in ("raw", "adapter"):
        e = ex[ex.method == meth].set_index("impossible_budget_%")["merged_%"]
        largest = int(at.loc[at.method == meth, "largest"].iloc[0])
        t3.append((m, meth, [e.get(b, np.nan) for b in (0.1, 1, 5)], largest))
    for meth, g in sw.groupby("method"):
        g = g.sort_values("threshold")
        ax.plot(g["impossible_%"], g["merged_%"], color=COLOR[m], label=f"{m} {LABEL[meth]}",
                mec=COLOR[m], **STYLE[meth])

# Table III as LaTeX (\input in the report); best value of each column in bold
best = [max(r[2][k] for r in t3) for k in range(3)]
tex = ["\\begin{tabular}{llcccc}", "\\toprule",
       "& & \\multicolumn{3}{c}{Merged (\\%) at impossible $\\leq$} & Largest \\\\",
       "Model & Method & 0.1\\% & 1\\% & 5\\% & cluster \\\\", "\\midrule"]
for m, meth, vals, largest in t3:
    cells = [f"\\textbf{{{v:.1f}}}" if np.isclose(v, b) else f"{v:.1f}" for v, b in zip(vals, best)]
    tex.append(f"{m if meth == 'raw' else ''} & {LABEL[meth]} & " + " & ".join(cells) + f" & {largest} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table_archive.tex").write_text("\n".join(tex) + "\n")
ax.set_xlim(-0.3, 10)
ax.set_ylim(40, 100)
ax.set_xlabel("faces in impossible clusters (%)")
ax.set_ylabel("faces merged (%)")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, handlelength=2.4,
           fontsize=5.5)
fig.tight_layout(pad=0.3, rect=(0, 0.27, 1, 1))
fig.savefig(OUT / "archive_tradeoff.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Archive: same-photo false matches by face size, with and without the collapse filter
# ---------------------------------------------------------------------------
note("\n== Archive: same-photo pairs closer than 0.3 (false matches), by size of the smaller face")
flags = deg.set_index("face_id")["degenerate"]
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.6), sharey=True)
for ax, m in zip(axes, COLOR):
    meta = pd.read_csv(f"results/{m.lower()}/faces.csv")
    emb = np.load(f"results/{m.lower()}/embeddings.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    small = meta[["w", "h"]].min(axis=1).to_numpy()
    a, b = [], []
    for _, idx in meta.groupby("image").groups.items():
        idx = np.asarray(idx)
        i, j = np.triu_indices(len(idx), 1)
        a.append(idx[i]), b.append(idx[j])
    a, b = np.concatenate(a), np.concatenate(b)
    dist = 1 - np.sum(emb[a] * emb[b], axis=1)
    pair_size = np.minimum(small[a], small[b])
    bad = meta["face_id"].map(flags).to_numpy()
    kept = ~(bad[a] | bad[b])
    sbin = pd.cut(pair_size, bins, labels=labels, right=False)
    res = pd.DataFrame({"size": sbin, "fm": dist < 0.3, "kept": kept})
    allp = res.groupby("size", observed=False)["fm"].mean() * 100
    filt = res[res.kept].groupby("size", observed=False)["fm"].mean() * 100
    note(f"{m}: all pairs {len(res)} ({100 * res.fm.mean():.2f}% false matches), after filter "
         f"{res.kept.sum()} ({100 * res[res.kept].fm.mean():.3f}%)\n" +
         pd.DataFrame({"no filter %": allp, "filter %": filt, "pairs": res.groupby("size", observed=False).size(),
                       "pairs kept": res[res.kept].groupby("size", observed=False).size()}).round(2).to_string())
    x = np.arange(len(labels))
    ax.bar(x - 0.19, allp.values, 0.36, color=COLOR[m], label="no filter")
    ax.bar(x + 0.19, filt.fillna(0).values, 0.36, color="white", edgecolor=COLOR[m], lw=0.8, hatch="////",
           label="collapse filter")
    for xi, v in zip(x, filt.fillna(0).values):  # filtered rates are ~0: write them so the bars are not missed
        ax.text(xi + 0.19, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=4.5, color="#555555")
    ax.set_xticks(x, labels, fontsize=5)
    ax.set_title(m)
    ax.set_xlabel("smaller face (px)")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("false matches (%)")
axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT / "archive_false_match_by_size.pdf")
plt.close(fig)

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print(f"\nSaved figures and numbers.txt in {OUT}/")
