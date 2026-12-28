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


def test_cat_ids_limits_the_average_to_those_classes(tmp_path):
    # Two classes; only class 5 is predicted. Over both classes AP is 0.5,
    # over class 5 alone it is 1.0.
    write_gt(tmp_path / "gt.json")
    gt = json.loads((tmp_path / "gt.json").read_text())
    gt["categories"].append({"id": 2, "name": "storage-tank"})
    gt["annotations"].append({"id": 3, "image_id": 0, "category_id": 2,
                              "bbox": [60, 10, 30, 30], "area": 900, "iscrowd": 0})
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9},
             {"image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40], "score": 0.8}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    both = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    only5 = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco",
                     cat_ids=[5])
    assert both["stats"][0] == pytest.approx(0.5)
    assert only5["stats"][0] == pytest.approx(1.0)
    assert only5["cat_ids"] == [5] and both["cat_ids"] is None


def test_per_class_ap_and_ground_truth_counts(tmp_path):
    write_gt(tmp_path / "gt.json")
    gt = json.loads((tmp_path / "gt.json").read_text())
    gt["categories"].append({"id": 2, "name": "storage-tank"})
    gt["annotations"].append({"id": 3, "image_id": 0, "category_id": 2,
                              "bbox": [60, 10, 30, 30], "area": 900, "iscrowd": 0})
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9},
             {"image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40], "score": 0.8}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    per = {c["category_id"]: c for c in out["per_class"]}
    assert per[5]["name"] == "vehicle" and per[5]["num_gt"] == 2
    assert per[5]["AP"] == pytest.approx(1.0) and per[5]["AP50"] == pytest.approx(1.0)
    assert per[2]["num_gt"] == 1 and per[2]["AP"] == pytest.approx(0.0)


def test_ap_per_max_detections(tmp_path):
    write_gt(tmp_path / "gt.json")
    # Image 0: a wrong box scored above the right one. With maxDets 1 the
    # right box is cut, so AP at the smallest limit is lower.
    preds = [{"image_id": 0, "category_id": 5, "bbox": [200, 200, 40, 40], "score": 0.95},
             {"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9},
             {"image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40], "score": 0.8}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    by_max = out["ap_by_max_dets"]
    assert set(by_max) == {"1", "10", "100"}
    assert by_max["100"] == pytest.approx(out["stats"][0])
    assert by_max["1"] < by_max["100"]
