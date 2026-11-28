import numpy as np
import pytest

from edgedet.inference.geometry import PAD_VALUE, LetterboxInfo, letterbox, unletterbox_boxes


def test_letterbox_landscape_pads_top_and_bottom() -> None:
    image = np.zeros((720, 1280, 3), np.uint8)
    out, info = letterbox(image, 640, 640)
    assert out.shape == (640, 640, 3)
    assert info == LetterboxInfo(scale=0.5, pad_left=0, pad_top=140)
    assert tuple(out[0, 0]) == PAD_VALUE  # padding is grey 114
    assert tuple(out[320, 320]) == (0, 0, 0)  # image content in the middle


def test_letterbox_portrait_pads_left_and_right() -> None:
    image = np.zeros((1080, 810, 3), np.uint8)
    out, info = letterbox(image, 640, 640)
    assert out.shape == (640, 640, 3)
    assert info.pad_top == 0
    assert info.pad_left == 80  # 810 * 640/1080 = 480 wide -> (640-480)/2


def test_letterbox_same_size_is_unchanged() -> None:
    image = np.random.default_rng(0).integers(0, 255, (320, 320, 3), np.uint8)
    out, info = letterbox(image, 320, 320)
    assert info == LetterboxInfo(scale=1.0, pad_left=0, pad_top=0)
    np.testing.assert_array_equal(out, image)


def test_boxes_round_trip() -> None:
    image = np.zeros((720, 1280, 3), np.uint8)
    _, info = letterbox(image, 640, 640)
    original = np.array([[100.0, 50.0, 600.0, 700.0]])
    in_model = original * info.scale + [info.pad_left, info.pad_top, info.pad_left, info.pad_top]
    back = unletterbox_boxes(in_model, info, 1280, 720)
    np.testing.assert_allclose(back, original, atol=1e-4)


def test_boxes_are_clipped_to_the_image() -> None:
    info = LetterboxInfo(scale=0.5, pad_left=0, pad_top=140)
    boxes = np.array([[-10.0, 100.0, 700.0, 600.0]])  # extends into the padding
    out = unletterbox_boxes(boxes, info, 1280, 720)
    assert out[0].tolist() == pytest.approx([0.0, 0.0, 1280.0, 720.0])
