"""Tests for src/predict.py. Uses synthetic data only (no dataset, no downloads)."""

import json

import numpy as np
import pytest
import torch

from src.config import CRACK_THRESHOLD
from src.model import build_model, save_checkpoint
from src.predict import Predictor, decide


def _make_checkpoint(tmp_path, class_names=("crack", "no_crack"), bias=(0.0, 5.0), run_id="test_run"):
    """Save a tiny fake model whose output does not depend on the image.

    Weights of the last layer are zero, so the logits always equal `bias`.
    That makes the expected crack score exactly computable.
    """
    model = build_model(pretrained=False)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor(bias))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, class_names=list(class_names), run_id=run_id)
    return path


def _image():
    return np.full((64, 64, 3), 128, dtype=np.uint8)


def test_decide_boundary_score_equal_to_threshold_is_crack():
    label, _ = decide(0.5, 0.5)
    assert label == "CRACK"
    label, _ = decide(0.4999, 0.5)
    assert label == "NO_CRACK"


def test_confidence_is_score_of_predicted_class():
    label, confidence = decide(0.8, 0.5)
    assert label == "CRACK"
    assert confidence == pytest.approx(0.8)

    label, confidence = decide(0.2, 0.5)
    assert label == "NO_CRACK"
    assert confidence == pytest.approx(0.8)  # 1 - 0.2


def test_class_mapping_comes_from_checkpoint(tmp_path):
    missing_json = tmp_path / "missing.json"

    # Order crack=0: logits (0, 5) -> crack score is the softmax of index 0 (small)
    path_a = _make_checkpoint(tmp_path, class_names=("crack", "no_crack"))
    pred_a = Predictor(path_a, device="cpu", threshold_path=missing_json)
    expected_a = float(torch.softmax(torch.tensor([0.0, 5.0]), dim=0)[0])
    result_a = pred_a.predict_array(_image())
    assert result_a.crack_score == pytest.approx(expected_a, abs=1e-5)
    assert result_a.label == "NO_CRACK"

    # Reversed order: crack is index 1 -> crack score is the softmax of index 1 (large)
    sub = tmp_path / "reversed"
    sub.mkdir()
    path_b = _make_checkpoint(sub, class_names=("no_crack", "crack"))
    pred_b = Predictor(path_b, device="cpu", threshold_path=missing_json)
    expected_b = float(torch.softmax(torch.tensor([0.0, 5.0]), dim=0)[1])
    result_b = pred_b.predict_array(_image())
    assert result_b.crack_score == pytest.approx(expected_b, abs=1e-5)
    assert result_b.label == "CRACK"


def test_threshold_override_changes_label(tmp_path):
    path = _make_checkpoint(tmp_path)  # crack score is about 0.0067
    predictor = Predictor(path, device="cpu", threshold_path=tmp_path / "missing.json")
    assert predictor.threshold == CRACK_THRESHOLD
    assert predictor.predict_array(_image()).label == "NO_CRACK"
    assert predictor.predict_array(_image(), threshold=0.0).label == "CRACK"
    assert predictor.predict_array(_image(), threshold=0.001).label == "CRACK"


def test_saved_threshold_used_only_when_run_id_matches(tmp_path):
    path = _make_checkpoint(tmp_path, run_id="test_run")

    matching = tmp_path / "matching.json"
    matching.write_text(json.dumps({"threshold": 0.2, "run_id": "test_run"}))
    assert Predictor(path, device="cpu", threshold_path=matching).threshold == pytest.approx(0.2)

    other = tmp_path / "other.json"
    other.write_text(json.dumps({"threshold": 0.2, "run_id": "some_other_run"}))
    predictor = Predictor(path, device="cpu", threshold_path=other)
    assert predictor.threshold == CRACK_THRESHOLD
    assert "different model run" in predictor.threshold_source

    # An explicitly passed threshold always wins
    assert Predictor(path, threshold=0.7, device="cpu", threshold_path=matching).threshold == pytest.approx(0.7)


def test_missing_checkpoint_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "does_not_exist.pt", device="cpu")


def test_bad_inputs_raise_friendly_errors(tmp_path):
    path = _make_checkpoint(tmp_path)
    predictor = Predictor(path, device="cpu", threshold_path=tmp_path / "missing.json")

    with pytest.raises(ValueError):
        predictor.predict_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        predictor.predict_bytes(b"")
    with pytest.raises(FileNotFoundError):
        predictor.predict_path(tmp_path / "no_such_image.jpg")
    with pytest.raises(ValueError):
        predictor.predict_array(_image(), threshold=1.5)
    with pytest.raises(ValueError):
        Predictor(path, threshold=-0.1, device="cpu")


def test_grayscale_input_and_determinism(tmp_path):
    path = _make_checkpoint(tmp_path)
    predictor = Predictor(path, device="cpu", threshold_path=tmp_path / "missing.json")

    gray = np.zeros((50, 70), dtype=np.uint8)
    first = predictor.predict_array(gray)
    second = predictor.predict_array(gray)
    assert 0.0 <= first.crack_score <= 1.0
    assert first.crack_score == second.crack_score
    assert first.inference_ms >= 0.0
