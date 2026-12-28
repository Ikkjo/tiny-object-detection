import pytest

from common.predictions import to_records


def test_coco_target_converts_xyxy_to_xywh():
    recs = to_records(7, [[10, 20, 30, 60]], [0.9], [3], "coco", 100)
    assert recs == [{"image_id": 7, "category_id": 3,
                     "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.9}]


def test_aitod_target_maps_and_drops_unmapped():
    boxes = [[0, 0, 5, 5], [1, 1, 4, 4], [2, 2, 9, 9]]
    recs = to_records(0, boxes, [0.5, 0.8, 0.7], [8, 4, 9], "aitod", 100)
    # motorcycle (4) dropped; truck (8) -> vehicle 5; boat (9) -> ship 3
    assert [(r["category_id"], r["score"]) for r in recs] == [(3, 0.7), (5, 0.5)]


def test_native_target_keeps_aitod_ids_and_drops_spare_slots():
    boxes = [[0, 0, 5, 5], [1, 1, 4, 4], [2, 2, 9, 9]]
    recs = to_records(0, boxes, [0.5, 0.8, 0.7], [5, 8, 0], "native", 100)
    # 8 is DETR's spare ninth slot, not an AI-TOD-v2 class
    assert [(r["category_id"], r["score"]) for r in recs] == [(0, 0.7), (5, 0.5)]


def test_sorted_by_score_and_capped():
    boxes = [[0, 0, 1, 1]] * 4
    recs = to_records(1, boxes, [0.1, 0.4, 0.3, 0.2], [1, 1, 1, 1], "coco", 2)
    assert [r["score"] for r in recs] == [0.4, 0.3]


def test_empty_input():
    assert to_records(1, [], [], [], "aitod", 1500) == []


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        to_records(1, [[0, 0, 1, 1]], [0.5, 0.6], [1], "coco", 10)


def test_unknown_target_raises():
    with pytest.raises(ValueError):
        to_records(1, [[0, 0, 1, 1]], [0.5], [1], "visdrone", 10)


def test_native_target_with_other_valid_ids():
    # e.g. an annotation file numbering its classes 1-8
    recs = to_records(0, [[0, 0, 1, 1]] * 2, [0.5, 0.6], [0, 8], "native", 10,
                      valid_ids=range(1, 9))
    assert [r["category_id"] for r in recs] == [8]
