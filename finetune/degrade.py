"""
Synthetic "1996 film archive" degradations for face crops (CS-433 ML4Science).

The CHC archive photos are scanned 1996 negatives: strong colour casts, under-
exposure, faded contrast, film grain, blur, black & white press photos and many
small faces. Public face datasets (LFW) are clean. We apply these degradations to
LFW face crops to get a *labelled* benchmark that looks like the archive.

All functions take and return a BGR uint8 image (H, W, 3) and a severity in [0, 1]
(0 = untouched, 1 = strongest). Severity scales are hand-chosen so that severity 1
roughly matches the worst archive photos we inspected.
"""

import cv2
import numpy as np


def color_cast(img, s, rng=None):
    """Magenta / blue cast of faded colour negatives: red+blue up, green down."""
    f = img.astype(np.float32)
    gain = np.array([1 + 0.35 * s, 1 - 0.35 * s, 1 + 0.20 * s], dtype=np.float32)  # B, G, R
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def underexpose(img, s, rng=None):
    """Dark, underexposed frames: gamma > 1 and lower gain."""
    f = img.astype(np.float32) / 255.0
    f = (f ** (1 + 1.5 * s)) * (1 - 0.5 * s)
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def fade(img, s, rng=None):
    """Faded, low-contrast print: pull pixels towards a lifted grey level."""
    f = img.astype(np.float32)
    mean = f.mean()
    f = mean + (f - mean) * (1 - 0.7 * s) + 25 * s
    return np.clip(f, 0, 255).astype(np.uint8)


def grain(img, s, rng=None):
    """Film grain: Gaussian noise, slightly correlated (blurred) like silver grain."""
    rng = rng if rng is not None else np.random.default_rng()
    noise = rng.normal(0, 28 * s, img.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.7)
    f = img.astype(np.float32) + noise[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def blur(img, s, rng=None):
    """Out-of-focus / motion blur."""
    if s <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), 0.1 + 2.5 * s)


def grayscale(img, s, rng=None):
    """Black & white press photos (blend with the grey version for s < 1)."""
    g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(g, s, img, 1 - s, 0)


def small_face(img, s, rng=None):
    """Small faces in group photos: downscale to a few dozen pixels and back.

    s = 0 keeps the crop, s = 1 goes down to 20 px (archive median face ~40 px).
    """
    h, w = img.shape[:2]
    target = int(round(max(h, w) * (1 - s) + 20 * s))
    if target >= max(h, w):
        return img.copy()
    factor = target / max(h, w)
    small = cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, s, rng=None):
    """Scanning / compression artefacts."""
    quality = int(round(95 - 80 * s))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img.copy()


DEGRADATIONS = {
    "color_cast": color_cast,
    "underexpose": underexpose,
    "fade": fade,
    "grain": grain,
    "blur": blur,
    "grayscale": grayscale,
    "small_face": small_face,
    "jpeg": jpeg,
}

# Order in which the random combination applies them (roughly the physical order:
# small subject -> optics -> film/print -> scan)
_FILM_ORDER = ["small_face", "blur", "underexpose", "fade", "color_cast", "grayscale", "grain", "jpeg"]


def film1996(img, s, rng=None):
    """Random combination of degradations, used as data augmentation.

    Each degradation is applied with probability 0.5 and a random severity in
    [0, s]; colour cast and grayscale are mutually exclusive (B&W press photos
    have no colour cast).
    """
    rng = rng if rng is not None else np.random.default_rng()
    out = img
    use_gray = rng.random() < 0.4
    for name in _FILM_ORDER:
        if name == "grayscale" and not use_gray:
            continue
        if name == "color_cast" and use_gray:
            continue
        if name == "grayscale" or rng.random() < 0.5:
            sev = 1.0 if name == "grayscale" else rng.uniform(0, s)
            out = DEGRADATIONS[name](out, sev, rng)
    return out


DEGRADATIONS["film1996"] = film1996


def apply(img, name, severity, rng=None):
    """Apply degradation `name` ('clean' = no-op) with the given severity."""
    if name == "clean" or severity <= 0:
        return img.copy()
    return DEGRADATIONS[name](img, float(severity), rng)


def conditions(severities=(0.25, 0.5, 0.75, 1.0)):
    """All (name, severity) evaluation conditions: clean + each degradation x severity."""
    out = [("clean", 0.0)]
    for name in DEGRADATIONS:
        for s in severities:
            out.append((name, float(s)))
    return out
