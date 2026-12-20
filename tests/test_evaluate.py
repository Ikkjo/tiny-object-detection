import json

import pytest

from evaluate import evaluate


def write_gt(path):
    gt = {
        "images": [{"id": 0, "width": 100, "height": 100, "file_name": "a.png"},
                   {"id": 1, "width": 100, "height": 100, "file_name": "b.png"}],
        "categories": [{"id": 5, "name": "vehicle"}],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40],
             "area": 1600, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40],
             "area": 1600, "iscrowd": 0},
        ],
    }
    path.write_text(json.dumps(gt))


def test_perfect_predictions_score_one(tmp_path):
    write_gt(tmp_path / "gt.json")
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9},
             {"image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40], "score": 0.8}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    assert out["stats"][0] == pytest.approx(1.0)
    assert out["num_predictions"] == 2
    assert "Average Precision" in out["summary"]


def test_no_predictions(tmp_path):
    write_gt(tmp_path / "gt.json")
    (tmp_path / "p.json").write_text("[]")
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    assert out["stats"] is None


def test_aitod_kind(tmp_path):
    pytest.importorskip("aitodpycocotools")
    write_gt(tmp_path / "gt.json")
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "aitod")
    assert out["kind"] == "aitod" and out["stats"] is not None
