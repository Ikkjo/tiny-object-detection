import hashlib
import json
import os

import pytest

from baselines.run_record import RunRecord, sha256_of


def test_creates_folder_and_writes_json(tmp_path):
    rec = RunRecord(str(tmp_path), "centernet-dla34", "coco-val")
    rec.write_json("settings.json", {"K": 100})
    with open(os.path.join(tmp_path, "centernet-dla34", "coco-val", "settings.json")) as f:
        assert json.load(f) == {"K": 100}
    rec.close()


def test_refuses_to_overwrite_finished_run(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    rec.write_json("predictions.json", [])
    rec.close()
    with pytest.raises(FileExistsError):
        RunRecord(str(tmp_path), "m", "r")
    RunRecord(str(tmp_path), "m", "r", overwrite=True).close()


def test_progress_logs_every_100_and_at_end(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    rec.start(250)
    for done in range(1, 251):
        rec.progress(done)
    rec.close()
    with open(os.path.join(tmp_path, "m", "r", "run.log")) as f:
        lines = f.read().splitlines()
    progress = [l for l in lines if "img/s" in l]
    assert len(progress) == 3            # 100, 200, 250
    assert "250/250 images" in progress[-1]


def test_sha256(tmp_path):
    p = tmp_path / "w.pth"
    p.write_bytes(b"weights")
    assert sha256_of(str(p)) == hashlib.sha256(b"weights").hexdigest()


def test_predictions_writer_streams_valid_json(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    w = rec.predictions_writer()
    w.add([{"image_id": 0, "score": 0.5}])
    w.add([])
    w.add([{"image_id": 1, "score": 0.4}, {"image_id": 1, "score": 0.3}])
    assert not os.path.exists(rec.path("predictions.json"))   # only after close
    w.close()
    rec.close()
    with open(rec.path("predictions.json")) as f:
        data = json.load(f)
    assert [r["score"] for r in data] == [0.5, 0.4, 0.3] and w.count == 3
    assert not os.path.exists(rec.path("predictions.json.partial"))


def test_predictions_writer_empty(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    w = rec.predictions_writer()
    w.close()
    rec.close()
    with open(rec.path("predictions.json")) as f:
        assert json.load(f) == []
