"""
Figure for the report: one face crop, clean and under every "1996 film" degradation.

    python finetune/show_degradations.py path/to/face.jpg --out degradations.png

Rows: severity 0.5 and 1.0; columns: the degradations of degrade.py.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import degrade

NAMES = {"color_cast": "colour cast", "underexpose": "underexposed", "fade": "faded", "grain": "grain",
         "blur": "blur", "grayscale": "black & white", "small_face": "small face", "jpeg": "JPEG",
         "film1996": "random combination"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="a face crop (any size, it is resized to 160 px)")
    parser.add_argument("--out", default="degradations.png")
    parser.add_argument("--severities", nargs="+", type=float, default=[0.5, 1.0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    s = 160 / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)

    names = list(degrade.DEGRADATIONS)
    fig, axes = plt.subplots(len(args.severities), len(names) + 1,
                             figsize=(1.45 * (len(names) + 1), 1.75 * len(args.severities)), squeeze=False)
    for r, sev in enumerate(args.severities):
        panels = [("clean", img)] + [
            (n, degrade.apply(img, n, sev, np.random.default_rng(args.seed))) for n in names]
        for c, (name, im) in enumerate(panels):
            ax = axes[r, c]
            if r > 0 and c == 0:  # the original is shown once, in the first row
                continue
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(NAMES.get(name, name), fontsize=8)
            if c == 0:
                ax.set_ylabel("original" if r == 0 else "", fontsize=8)
            if c == 1:
                ax.set_ylabel(f"severity {sev:g}", fontsize=8)
        if r > 0:
            axes[r, 0].axis("off")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
