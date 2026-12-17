"""Review cross-photo matches for the 1996 archive. Run from the repository root."""

import os
import sys
import json
import random
import itertools
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def sample(x, m, rng, n=100, pool=None):
    """Find the last feasible merge. Once a cluster contains a duplicate photo, all its supersets do too."""
    tree = linkage(pdist(x, "cosine"), method="average")
    photos = m.image.tolist()

    def groups(t):
        d = {}
        for i, k in enumerate(fcluster(tree, t, criterion="distance")):
            d.setdefault(k, []).append(i)
        bad = sum(len(g) for g in d.values() if len({photos[i] for i in g}) < len(g))
        return list(d.values()), bad

    ts = np.unique(np.r_[0.2, tree[(tree[:, 2] > 0.2) & (tree[:, 2] < 0.8), 2], 0.8])
    lo, hi = -1, len(ts)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if groups(ts[mid])[1] <= 0.01 * len(m):
            lo = mid
        else:
            hi = mid
    if lo < 0:
        raise ValueError("No eligible threshold")
    gs, bad = groups(ts[lo])
    ids = m.face_id.tolist()
    pairs = [
        (ids[i], ids[j])
        for g in gs
        for i, j in itertools.combinations(g, 2)
        if photos[i] != photos[j]
    ]
    if pool is not None:
        pool.update(tuple(sorted(p)) for p in pairs)
    return rng.sample(pairs, n), dict(
        threshold=float(ts[lo]),
        impossible_pct=100 * bad / len(m),
        merged_pct=100 * sum(len(g) for g in gs if len(g) > 1) / len(m),
        eligible_pairs=len(pairs),
    )


def extra_sample(pools, previous):
    """Remove all baseline matches and previously reviewed pairs, regardless of order."""
    seen = {tuple(sorted(t["pair"])) for t in previous["tasks"]}
    exclusive = {tuple(sorted(p)) for p in pools["adapter"]} - {
        tuple(sorted(p)) for p in pools["raw"]
    }
    remaining = sorted(exclusive - seen)
    if len(remaining) < 100:
        raise ValueError("Fewer than 100 unseen adapter-only pairs.")
    rng = random.Random(20261218)
    tasks = [
        dict(pair=rng.sample(pair, 2), models=["adapter_only"])
        for pair in rng.sample(remaining, 100)
    ]
    info = dict(
        adapter_only_total=len(exclusive),
        previously_seen=len(exclusive & seen),
        eligible_unseen=len(remaining),
        thresholds={k: v["threshold"] for k, v in previous["stats"].items()},
    )
    return dict(stats={"adapter_only": info}, tasks=tasks, answers=[])


def prepare(src, previous=None):
    import finetune_faces as ft

    m = pd.read_csv(src / "faces.csv", dtype={"face_id": str})
    flags = (
        pd.read_csv(src / "faces_degenerate.csv", dtype={"face_id": str})
        .set_index("face_id")
        .degenerate
    )
    x = np.load(src / "embeddings.npy")
    deg = (
        flags.loc[m.face_id]
        .astype(str)
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0})
    )
    if (
        not m.face_id.is_unique
        or len(m) != 6331
        or x.shape != (6331, 512)
        or deg.isna().any()
        or len(deg) != len(m)
        or deg.sum() != 2522
        or m.image.isna().any()
    ):
        raise ValueError(
            "Unexpected archive or filter. Check faces.csv and faces_degenerate.csv."
        )
    keep = deg.to_numpy() == 0
    m = m[keep].reset_index(drop=True)
    x = x[keep]
    print("Applying the ArcFace adapter to 3,809 faces…", flush=True)
    y = ft.load_adapter("ArcFace").predict(ft.l2n(x), batch_size=1024, verbose=0)
    rng = random.Random(20261217)
    selected = {}
    stats = {}
    pools = {"raw": set(), "adapter": set()}
    for name, v in [("raw", x), ("adapter", y)]:
        pairs, stats[name] = sample(ft.l2n(v).astype(float), m, rng, pool=pools[name])
        for p in pairs:
            selected.setdefault(p, []).append(name)
    tasks = [dict(pair=rng.sample(p, 2), models=names) for p, names in selected.items()]
    rng.shuffle(tasks)
    if previous is not None:
        if previous["tasks"] != tasks or any(
            stats[k]["eligible_pairs"] != previous["stats"][k]["eligible_pairs"]
            or abs(stats[k]["threshold"] - previous["stats"][k]["threshold"]) > 1e-7
            for k in stats
        ):
            raise ValueError(
                "Original sample or thresholds could not be reproduced. No new audit saved."
            )
        return extra_sample(pools, previous)
    return dict(stats=stats, tasks=tasks, answers=[])


def report(state):
    lines = [
        "Blind review, one reviewer, 100 uniformly sampled cross-photo pairs per model, seed 20261217.",
        "Largest average-linkage cosine threshold in [0.20,0.80] with at most 1% of retained faces in impossible clusters.",
    ]
    extra = "adapter_only" in state["stats"]
    if extra:
        lines[0] = (
            "Exploratory, unblinded review. One reviewer, 100 unseen cross-photo pairs sampled uniformly without replacement from adapter-only matches, seed 20261218."
        )
    for name, info in state["stats"].items():
        a = [
            v
            for task, v in zip(state["tasks"], state["answers"])
            if name in task["models"]
        ]
        s, d, u = [a.count(k) for k in "sdu"]
        n = s + d
        lines.append(f"{name}: {info} | same={s}, different={d}, uncertain={u}")
        if n:
            p = s / n
            z = 1.96
            den = 1 + z * z / n
            c = (p + z * z / (2 * n)) / den
            w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
            lines.append(
                f"Precision excluding uncertain: {p:.1%} (approx. Wilson 95% CI {max(0,c-w):.1%}–{min(1,c+w):.1%})."
            )
    if not extra:
        lines.append(
            f"Shared pairs reviewed once: {200-len(state['tasks'])}. Intervals are descriptive, not a test of the difference."
        )
    return "\n".join(lines)


def gui(src, out, state, context=None):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("EPFL 1996 · Blind review")
    tasks = state["tasks"]
    a = state["answers"]
    if "adapter_only" in state.get("stats", {}):
        root.title("EPFL 1996 · Additional pair review")
    browsing = bool(context and len(a) == len(tasks))
    position = 0
    if context:
        original, indices, lookup = context
        root.title("Context review · Click either image to enlarge")
        tk.Label(
            root, text="Click a photo to enlarge · Click a face to zoom · Drag to pan"
        ).pack()
    title = tk.Label(root, font=("Helvetica", 18, "bold"))
    title.pack(pady=16)
    frame = tk.Frame(root)
    frame.pack()
    panels = [tk.Label(frame) for _ in range(2)]
    for j, panel in enumerate(panels):
        panel.grid(row=1, column=j, padx=6)
    if context:
        width = max(300, min(850, root.winfo_screenwidth() // 2 - 40))
        filenames = [
            tk.Label(frame, wraplength=width, font=("Helvetica", 13, "bold"))
            for _ in panels
        ]
        for j, label in enumerate(filenames):
            label.grid(row=0, column=j, pady=3)
        size = max(140, min(320, (root.winfo_screenheight() - 200) // 3))
        zooms = [
            tk.Canvas(
                frame, width=size, height=size, bg="#192231", highlightthickness=0
            )
            for _ in panels
        ]
        for j, c in enumerate(zooms):
            c.grid(row=2, column=j, pady=4)
    buttons = tk.Frame(root)
    buttons.pack(pady=18)

    def draw():
        i = position if browsing else len(a)
        if i == len(tasks):
            if context:
                result = finalize(original, indices, a, out)
            else:
                result = report(state)
                (out / "summary_crops.txt").write_text(result)
            print(result, flush=True)
            root.destroy()
            return
        title.config(text=f"Pair {i+1} / {len(tasks)}    ·    Same person?")
        if browsing:
            answer = {"s": "Same person", "d": "Different people", "u": "Unsure"}[a[i]]
            title.config(text=f"Pair {i+1} / {len(tasks)} · {answer} · Read only")
        for j, (panel, f) in enumerate(zip(panels, tasks[i]["pair"])):
            if context:
                path, rect = lookup[f]
                with Image.open(path) as im:
                    full = im.convert("RGB")
                filenames[j].config(text=path.name)
                height = min(650, max(160, root.winfo_screenheight() - size - 260))
                x, y, w, h = rect
                face_zoom(zooms[j], full.crop((x, y, x + w, y + h)), size)
                panel.photo = ImageTk.PhotoImage(marked(full, rect, width, height))
                panel.config(image=panel.photo, cursor="hand2")
                panel.bind(
                    "<Button-1>", lambda event, img=full, r=rect: enlarge(root, img, r)
                )
                continue
            with Image.open(src / "crops" / (f + ".jpg")) as im:
                k = 340 / max(im.size)
                img = im.convert("RGB").resize(
                    tuple(max(1, round(v * k)) for v in im.size),
                    Image.Resampling.LANCZOS,
                )
                box = Image.new("RGB", (360, 360), "#192231")
                box.paste(img, ((360 - img.width) // 2, (360 - img.height) // 2))
                panel.photo = ImageTk.PhotoImage(box)
                panel.config(image=panel.photo)

    last = 0

    def action(k):
        nonlocal last, position
        if browsing:
            if k in ("left", "right"):
                position = max(
                    0, min(len(tasks) - 1, position + (1 if k == "right" else -1))
                )
                draw()
            return
        if time.monotonic() - last < 0.3:
            return
        if k == "backspace" and a:
            a.pop()
        elif k in ("s", "d", "u"):
            a.append(k)
        else:
            return
        last = time.monotonic()
        save(out / ("context.json" if context else "audit.json"), state)
        draw()

    controls = [
        ("s", "S · Same person"),
        ("d", "D · Different people"),
        ("u", "U · Unsure"),
        ("backspace", "⌫ Back"),
    ]
    if browsing:
        controls = [("left", "← Previous"), ("right", "Next →")]
    for k, label in controls:
        tk.Button(buttons, text=label, command=lambda k=k: action(k)).pack(
            side="left", padx=4
        )
    root.bind("<KeyPress>", lambda e: action(e.keysym.lower()))
    draw()
    root.mainloop()


def face_zoom(canvas, face, size):
    from PIL import Image, ImageTk

    canvas.delete("all")
    item = canvas.create_image(size / 2, size / 2)
    level = 0
    anchor = None

    def paint():
        factor = (1, 2, 4)[level]
        scale = size * factor / max(face.size)
        dims = tuple(max(1, round(v * scale)) for v in face.size)
        canvas.photo = ImageTk.PhotoImage(face.resize(dims, Image.Resampling.LANCZOS))
        canvas.itemconfigure(item, image=canvas.photo)
        canvas.coords(item, size / 2, size / 2)
        canvas.delete("badge")
        canvas.create_text(
            8, 8, text=f"{factor}×", anchor="nw", fill="#00ffbd", tags="badge"
        )

    def press(e):
        nonlocal anchor
        anchor = (e.x, e.y, *canvas.coords(item))

    def drag(e):
        if not anchor:
            return
        x, y, cx, cy = anchor

        def limit(v, length):
            d = max(0, (length - size) / 2)
            return size / 2 + max(-d, min(d, v - size / 2))

        canvas.coords(
            item,
            limit(cx + e.x - x, canvas.photo.width()),
            limit(cy + e.y - y, canvas.photo.height()),
        )

    def release(e):
        nonlocal level, anchor
        if anchor and abs(e.x - anchor[0]) + abs(e.y - anchor[1]) < 5:
            level = (level + 1) % 3
            paint()
        anchor = None

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    paint()


def marked(full, rect, width, height):
    from PIL import Image, ImageDraw

    scale = min(max(300, width) / full.width, max(160, height) / full.height)
    photo = full.resize(
        (max(1, round(full.width * scale)), max(1, round(full.height * scale))),
        Image.Resampling.LANCZOS,
    )
    draw = ImageDraw.Draw(photo)
    x, y, w, h = rect
    for pad, color, stroke in [(6, "black", 5), (5, "#00ffbd", 3)]:
        draw.rectangle(
            (
                x * scale - pad,
                y * scale - pad,
                (x + w) * scale + pad,
                (y + h) * scale + pad,
            ),
            outline=color,
            width=stroke,
        )
    return photo


def enlarge(root, img, rect):
    import tkinter as tk
    from PIL import ImageTk

    win = tk.Toplevel(root)
    win.title("Full photograph · Click to close")
    pic = ImageTk.PhotoImage(
        marked(
            img, rect, root.winfo_screenwidth() - 100, root.winfo_screenheight() - 150
        )
    )
    label = tk.Label(win, image=pic)
    label.image = pic
    label.pack()
    win.bind("<Escape>", lambda e: win.destroy())
    label.bind("<Button-1>", lambda e: win.destroy())


def finalize(original, indices, answers, out):
    revised = list(original["answers"])
    for idx, value in zip(indices, answers, strict=True):
        revised[idx] = value
    final = dict(original, answers=revised)
    save(out / "audit_reviewed.json", final)
    result = (
        "CROP ONLY\n"
        + report(original)
        + "\n\nAFTER CONTEXT REVIEW\n"
        + f"{len(indices)} unique uncertain pairs reviewed with full photographs by the same reviewer.\n"
        + report(final)
    )
    (out / "summary_reviewed.txt").write_text(result)
    return result


def review(src, out, state, photos, browse=False):
    from tkinter import filedialog

    indices = [i for i, v in enumerate(state["answers"]) if v == "u"]
    if not indices:
        print("No uncertain pairs.")
        return
    tasks = [state["tasks"][i] for i in indices]
    path = out / "context.json"
    sub = (
        json.loads(path.read_text()) if path.exists() else dict(tasks=tasks, answers=[])
    )
    if browse and len(sub["answers"]) != len(tasks):
        sys.exit("Finish --review first.")
    if sub["tasks"] != tasks:
        sys.exit("Review mismatch. Check the original audit.")
    if len(sub["answers"]) == len(tasks) and not browse:
        print(finalize(state, indices, sub["answers"], out))
        return
    meta = pd.read_csv(src / "faces.csv", dtype={"face_id": str}).set_index("face_id")
    if not meta.index.is_unique:
        sys.exit("Duplicate face identifiers.")
    faces = {f for t in tasks for f in t["pair"]}
    names = {meta.loc[f, "image"] for f in faces}
    while True:
        if not photos or not photos.is_dir():
            folder = filedialog.askdirectory(
                title="Select the original photo dataset (all rolls)",
                initialdir=src.parent.parent,
            )
            if not folder:
                return
            photos = Path(folder)
        found = {}
        for p in photos.rglob("*"):
            if p.name in names and p.is_file():
                if p.name in found:
                    sys.exit("Duplicate photo names. Select a single original dataset.")
                found[p.name] = p
        if len(found) == len(names):
            break
        print(
            f"Missing {len(names)-len(found)} photos. Select the folder containing all rolls.",
            flush=True,
        )
        photos = None
    lookup = {}
    for f in faces:
        row = meta.loc[f]
        lookup[f] = (found[row.image], tuple(int(row[k]) for k in ("x", "y", "w", "h")))
    gui(src, out, sub, (state, indices, lookup))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Blind pair audit for the 1996 archive"
    )
    parser.add_argument("--archive", type=Path, default=Path("results/arcface"))
    parser.add_argument(
        "--review", action="store_true", help="Revisit uncertain pairs only"
    )
    parser.add_argument("--photos", type=Path, help="Original photograph root")
    parser.add_argument(
        "--browse",
        action="store_true",
        help="Inspect completed context review without changing answers",
    )
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Separate audit of 100 previously unseen adapter-only pairs",
    )
    args = parser.parse_args()
    if args.browse:
        args.review = True
    os.umask(0o077)
    src = args.archive
    out = Path("results/audit_arcface_1996")
    if not src.is_dir():
        sys.exit("Run from ML-project or specify --archive.")
    previous = None
    if args.extra:
        baseline = out / "audit.json"
        if not baseline.is_file():
            sys.exit("Missing original audit.json.")
        previous = json.loads(baseline.read_text())
        if len(previous["tasks"]) != len(previous["answers"]):
            sys.exit("Complete the original audit first.")
        out = out / "adapter_only"
    out.mkdir(parents=True, exist_ok=True)
    file = out / "audit.json"
    if not file.exists():
        if args.review:
            sys.exit("Original audit.json missing. Check --archive.")
        save(file, prepare(src, previous))
    state = json.loads(file.read_text())
    if args.review:
        if len(state["answers"]) != len(state["tasks"]):
            sys.exit("Finish the first pass before context review.")
        review(src, out, state, args.photos or None, args.browse)
    elif len(state["answers"]) == len(state["tasks"]):
        print(report(state))
    else:
        gui(src, out, state)
