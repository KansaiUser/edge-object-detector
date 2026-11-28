import numpy as np
import pytest

from edgedet.inference.end2end import decode_end2end
from edgedet.inference.geometry import LetterboxInfo

NAMES = ("person", "bicycle", "car")
IDENTITY = LetterboxInfo(scale=1.0, pad_left=0, pad_top=0)


def rows(*items: tuple[float, ...]) -> np.ndarray:
    return np.array(items, dtype=np.float32).reshape(-1, 6)


def test_threshold_and_sorting() -> None:
    data = rows(
        (0, 0, 10, 10, 0.50, 2),
        (0, 0, 10, 10, 0.90, 0),
        (0, 0, 10, 10, 0.10, 1),  # below threshold
        (0, 0, 0, 0, 0.0, 0),  # padding row as produced by the model's top-k
    )
    dets = decode_end2end(data, IDENTITY, 100, 100, 0.25, None, NAMES)
    assert [(d.class_name, round(d.confidence, 2)) for d in dets] == [("person", 0.9), ("car", 0.5)]


def test_class_filter() -> None:
    data = rows((0, 0, 10, 10, 0.9, 0), (0, 0, 10, 10, 0.8, 2))
    dets = decode_end2end(data, IDENTITY, 100, 100, 0.25, frozenset({2}), NAMES)
    assert [d.class_name for d in dets] == ["car"]


def test_coordinates_are_mapped_back_to_the_frame() -> None:
    info = LetterboxInfo(scale=0.5, pad_left=0, pad_top=140)  # 1280x720 -> 640x640
    data = rows((50, 165, 300, 490, 0.9, 0))
    (det,) = decode_end2end(data, info, 1280, 720, 0.25, None, NAMES)
    assert (det.x1, det.y1, det.x2, det.y2) == pytest.approx((100, 50, 600, 700))


def test_unknown_class_id_gets_a_placeholder_name() -> None:
    (det,) = decode_end2end(rows((0, 0, 1, 1, 0.9, 7)), IDENTITY, 10, 10, 0.25, None, NAMES)
    assert det.class_id == 7
    assert det.class_name == "class_7"


def test_empty_result() -> None:
    assert decode_end2end(rows((0, 0, 1, 1, 0.1, 0)), IDENTITY, 10, 10, 0.25, None, NAMES) == ()


def test_rejects_wrong_layout() -> None:
    with pytest.raises(ValueError, match="N, 6"):
        decode_end2end(np.zeros((84, 8400), np.float32), IDENTITY, 10, 10, 0.25, None, NAMES)
