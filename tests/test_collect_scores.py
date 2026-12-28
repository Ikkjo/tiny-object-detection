import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "evaluation"))

import collect_scores  # noqa: E402


def write_run(root, model, run, kind, stats, ann="aitodv2_test.json", n=5):
    d = root / model / run
    d.mkdir(parents=True)
    (d / "scores.json").write_text(json.dumps({
        "kind": kind, "ann_file": f"/data/{ann}", "pred_file": "p.json",
        "num_predictions": n, "stats": stats}))


def test_aitod_row_picks_columns_by_index_and_marks_missing_bins(tmp_path):
    stats = [i / 100 for i in range(19)]
    stats[1] = -1.0  # AP at IoU 0.25 is not computed
    stats[4] = -1.0  # a bin without ground truth
    write_run(tmp_path, "m", "aitod-test", "aitod-fast", stats, n=1234)
    out = collect_scores.table(collect_scores.load_runs(str(tmp_path)), "aitod")
    row = out.splitlines()[2]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[:4] == ["m", "aitod-test", "aitodv2_test.json", "1,234"]
    assert cells[4] == "0.0"     # AP = stats[0]
    assert cells[5] == "2.0"     # AP50 = stats[2]
    assert cells[7] == "n/a"     # AP vt = stats[4] = -1
    assert cells[-1] == "18.0"   # oLRP FN = stats[18]


def test_kinds_are_kept_apart_and_runs_filter(tmp_path):
    write_run(tmp_path, "a", "coco-val", "coco", [0.5] * 12, ann="instances_val2017.json")
    write_run(tmp_path, "a", "aitod-test", "aitod", [0.1] * 19)
    write_run(tmp_path, "b", "aitod-test", "aitod", [0.2] * 19)
    rows = collect_scores.load_runs(str(tmp_path))
    assert len(collect_scores.table(rows, "coco").splitlines()) == 3
    assert len(collect_scores.table(rows, "aitod").splitlines()) == 4
    only_b = collect_scores.load_runs(str(tmp_path), runs=["coco-val"])
    assert [r["model"] for r in only_b] == ["a"]


def test_run_without_stats_is_skipped(tmp_path):
    d = tmp_path / "m" / "r"
    d.mkdir(parents=True)
    (d / "scores.json").write_text(json.dumps({
        "kind": "aitod", "ann_file": "x.json", "pred_file": "p",
        "num_predictions": 0, "stats": None, "summary": "no predictions"}))
    assert collect_scores.load_runs(str(tmp_path)) == []


def test_scores_file_option(tmp_path):
    write_run(tmp_path, "m", "aitod-test", "aitod", [0.1] * 19)
    d = tmp_path / "m" / "aitod-test"
    (d / "scores-mapped.json").write_text((d / "scores.json").read_text())
    assert len(collect_scores.load_runs(str(tmp_path), scores_file="scores-mapped.json")) == 1
    assert collect_scores.load_runs(str(tmp_path), scores_file="nope.json") == []


def test_per_class_table_lists_ap_per_class_and_skips_runs_without_it(tmp_path):
    write_run(tmp_path, "old", "r", "aitod", [0.1] * 19)   # no per_class
    d = tmp_path / "new" / "r"
    d.mkdir(parents=True)
    (d / "scores.json").write_text(json.dumps({
        "kind": "aitod-fast", "ann_file": "/a/v2.json", "pred_file": "p",
        "num_predictions": 3, "stats": [0.1] * 19,
        "per_class": [
            {"category_id": 0, "name": "airplane", "num_gt": 854, "AP": 0.5, "AP50": 0.8},
            {"category_id": 1, "name": "bridge", "num_gt": 802, "AP": -1.0, "AP50": -1.0}]}))
    lines = collect_scores.per_class_table(collect_scores.load_runs(str(tmp_path))).splitlines()
    assert lines[0] == "| model | run | airplane (854) | bridge (802) |"
    assert lines[2] == "| new | r | 50.0 | n/a |"
    assert len(lines) == 3


def test_per_class_table_matches_classes_by_name_not_id(tmp_path):
    # AI-TOD v1 numbers the same classes 1-8, v2 0-7.
    for model, first_id in (("v2", 0), ("v1", 1)):
        d = tmp_path / model / "r"
        d.mkdir(parents=True)
        (d / "scores.json").write_text(json.dumps({
            "kind": "aitod-fast", "ann_file": "a", "pred_file": "p",
            "num_predictions": 1, "stats": [0.1] * 19,
            "per_class": [
                {"category_id": first_id, "name": "airplane", "num_gt": 9, "AP": 0.5, "AP50": 0.8},
                {"category_id": first_id + 1, "name": "bridge", "num_gt": 9, "AP": 0.2, "AP50": 0.3}]}))
    lines = collect_scores.per_class_table(collect_scores.load_runs(str(tmp_path))).splitlines()
    assert lines[2] == "| v1 | r | 50.0 | 20.0 |"
    assert lines[3] == "| v2 | r | 50.0 | 20.0 |"
