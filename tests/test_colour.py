import numpy as np

from api.colour import estimate_colour, update_track_colour


def paint_crop(bgr, height=120, width=160):
    """Synthetic detector crop with dark non-paint borders and a central body panel."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[34:96, 20:140] = np.asarray(bgr, dtype=np.uint8)
    return image


def test_identifies_common_chromatic_paint_colours():
    assert estimate_colour(paint_crop((0, 0, 220))) == "red"
    assert estimate_colour(paint_crop((220, 0, 0))) == "blue"
    assert estimate_colour(paint_crop((0, 160, 0))) == "green"
    assert estimate_colour(paint_crop((0, 150, 220))) == "orange"


def test_identifies_neutral_paint_colours():
    assert estimate_colour(paint_crop((235, 235, 235))) == "white"
    assert estimate_colour(paint_crop((30, 30, 30))) == "black"
    assert estimate_colour(paint_crop((150, 150, 150))) == "silver / gray"


def test_rejects_small_and_mixed_colour_crops():
    assert estimate_colour(np.zeros((8, 8, 3), dtype=np.uint8)) == "unknown"
    mixed = paint_crop((0, 0, 220))
    mixed[34:96, 80:140] = (220, 0, 0)
    assert estimate_colour(mixed) == "unknown"


def test_track_colour_waits_for_repeated_consistent_observations():
    record = {"colour": "unknown", "colour_votes": []}
    blue = paint_crop((220, 0, 0))
    assert update_track_colour(record, blue) == "unknown"
    assert update_track_colour(record, blue) == "unknown"
    assert update_track_colour(record, blue) == "blue"
    assert record["colour_confidence"] == 1.0
