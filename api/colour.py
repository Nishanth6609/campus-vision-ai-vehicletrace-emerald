"""Vehicle paint-colour estimation and temporal consensus helpers."""

from __future__ import annotations

from collections import Counter
from math import ceil
from typing import Any

import cv2
import numpy as np


def estimate_colour(crop: Any) -> str:
    """Return a conservative paint-colour estimate from a vehicle detection crop.

    The central/lower body ROI avoids much of the windscreen, tyres and road.
    Ambiguous or mixed crops return "unknown" instead of guessing.
    """
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return "unknown"
    if crop.ndim != 3 or crop.shape[2] != 3:
        return "unknown"

    height, width = crop.shape[:2]
    if height < 12 or width < 12:
        return "unknown"

    # Vehicle bodywork usually occupies the central and lower-middle portion
    # of a detector box. Avoid the roof/glass and the bottom tyre/road boundary.
    x1, x2 = int(width * 0.12), int(width * 0.88)
    y1, y2 = int(height * 0.28), int(height * 0.80)
    roi = crop[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return "unknown"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hue, saturation, value = cv2.split(hsv)
    lightness = lab[:, :, 0].astype(np.float32)

    # Ignore very dark shadow pixels and near-clipped glare. Keep enough dark
    # pixels for black paint to remain distinguishable.
    valid = (value >= 22) & (value <= 250)
    if int(valid.sum()) < max(12, int(valid.size * 0.12)):
        return "unknown"

    valid_saturation = saturation[valid]
    low_chroma = valid & (saturation < 42)
    neutral_ratio = float(low_chroma.sum()) / float(valid.sum())

    # Neutral paint is accepted only when most of the usable body pixels are
    # genuinely low-chroma; otherwise mixed body/background samples are unknown.
    if neutral_ratio >= 0.72:
        median_l = float(np.median(lightness[low_chroma]))
        if median_l < 58:
            return "black"
        if median_l >= 205:
            return "white"
        if 58 <= median_l < 205:
            return "silver / gray"
        return "unknown"

    chromatic = valid & (saturation >= 42) & (value >= 38)
    if int(chromatic.sum()) < max(10, int(valid.sum() * 0.16)):
        return "unknown"

    # Aggregate saturation-weighted votes by colour family. This handles the
    # red hue wrap-around and avoids a single noisy hue-bin deciding the label.
    h = hue[chromatic].astype(np.int16)
    weights = saturation[chromatic].astype(np.float32)
    family_weights = {
        "red": float(weights[(h < 9) | (h >= 172)].sum()),
        "orange": float(weights[(h >= 9) & (h < 25)].sum()),
        "yellow": float(weights[(h >= 25) & (h < 34)].sum()),
        "green": float(weights[(h >= 34) & (h < 86)].sum()),
        "blue": float(weights[(h >= 86) & (h < 132)].sum()),
        "purple": float(weights[(h >= 132) & (h < 172)].sum()),
    }
    total_weight = sum(family_weights.values())
    if total_weight <= 0:
        return "unknown"
    ranked = sorted(family_weights.items(), key=lambda item: item[1], reverse=True)
    winner, winning_weight = ranked[0]
    runner_up_weight = ranked[1][1]
    dominance = winning_weight / total_weight

    # Reject mixed-colour, heavily occluded or poorly illuminated crops.
    if dominance < 0.48 or winning_weight < runner_up_weight * 1.25:
        return "unknown"
    return winner


def update_track_colour(record: dict[str, Any], crop: Any) -> str:
    """Only publish a colour after repeated, sufficiently consistent observations."""
    observed = estimate_colour(crop)
    if observed == "unknown":
        return record.get("colour", "unknown")

    votes = record.setdefault("colour_votes", [])
    votes.append(observed)
    del votes[:-45]

    counts = Counter(votes)
    winner, count = counts.most_common(1)[0]
    required = max(3, ceil(len(votes) * 0.35))
    if count >= required:
        record["colour"] = winner
        record["colour_confidence"] = round(count / len(votes), 3)
    return record.get("colour", "unknown")
