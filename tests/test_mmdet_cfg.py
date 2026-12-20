import pytest

from baselines.mmdet_cfg import adapt_test_pipeline, set_max_detections

CORNERNET_PIPELINE = [
    {"type": "LoadImageFromFile"},
    {"type": "RandomCenterCropPad", "crop_size": None, "test_mode": True,
     "test_pad_mode": ["logical_or", 127]},
    {"type": "PackDetInputs", "meta_keys": ("img_id", "border")},
]
UPDATE_PIPELINE = [
    {"type": "LoadImageFromFile"},
    {"type": "Resize", "scale": (1333, 800), "keep_ratio": True},
    {"type": "LoadAnnotations", "with_bbox": True},
    {"type": "PackDetInputs"},
]


def test_no_factor_only_drops_annotations():
    out = adapt_test_pipeline(UPDATE_PIPELINE, None)
    assert [s["type"] for s in out] == ["LoadImageFromFile", "Resize", "PackDetInputs"]
    assert out[1]["scale"] == (1333, 800)


def test_factor_replaces_resize():
    out = adapt_test_pipeline(UPDATE_PIPELINE, 2.0)
    assert out[1] == {"type": "Resize", "scale_factor": 2.0, "keep_ratio": True}


def test_factor_inserts_resize_when_missing():
    out = adapt_test_pipeline(CORNERNET_PIPELINE, 1.0)
    assert [s["type"] for s in out] == ["LoadImageFromFile", "Resize",
                                       "RandomCenterCropPad", "PackDetInputs"]
    assert out[1]["scale_factor"] == 1.0
    # CornerNet packs only listed meta keys; the scale factor must travel too
    assert "scale_factor" in out[-1]["meta_keys"]


def test_input_not_mutated():
    adapt_test_pipeline(UPDATE_PIPELINE, 2.0)
    adapt_test_pipeline(CORNERNET_PIPELINE, 2.0)
    assert UPDATE_PIPELINE[1]["scale"] == (1333, 800)
    assert CORNERNET_PIPELINE[-1]["meta_keys"] == ("img_id", "border")


def test_missing_loader_raises():
    with pytest.raises(ValueError):
        adapt_test_pipeline([{"type": "PackDetInputs"}], 2.0)


def test_cornernet_limits():
    cfg = {"corner_topk": 100, "local_maximum_kernel": 3, "max_per_img": 100}
    out = set_max_detections(cfg, 1500)
    assert out["max_per_img"] == 1500 and out["corner_topk"] == 1500
    assert cfg["max_per_img"] == 100


def test_update_limits():
    cfg = {"nms_pre": 1000, "score_thr": 0.05, "max_per_img": 100}
    out = set_max_detections(cfg, 1500)
    assert out["nms_pre"] == 1500 and out["max_per_img"] == 1500
    assert set_max_detections(cfg, 100)["nms_pre"] == 1000
