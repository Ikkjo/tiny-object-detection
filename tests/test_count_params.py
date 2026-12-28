import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "evaluation"))

import count_params  # noqa: E402

torch = pytest.importorskip("torch")


def test_counts_float_weights_and_skips_bn_statistics():
    sd = {
        "backbone.conv.weight": torch.zeros(4, 3, 3, 3),   # 108
        "backbone.bn.weight": torch.zeros(4),              # 4
        "backbone.bn.running_mean": torch.zeros(4),        # skipped
        "backbone.bn.running_var": torch.zeros(4),         # skipped
        "backbone.bn.num_batches_tracked": torch.tensor(5),  # skipped (int)
        "head.fc.weight": torch.zeros(2, 10),              # 20
    }
    per = count_params.count(sd)
    assert per == {"backbone": 112, "head": 20}


def test_finds_weights_under_common_keys():
    sd = {"a.w": torch.zeros(1)}
    assert count_params.weights_of({"state_dict": sd, "meta": {}}) == (sd, "state_dict")
    assert count_params.weights_of({"model": sd}) == (sd, "model")
    assert count_params.weights_of({"ema": {"module": sd}}) == (sd, "ema.module")
    assert count_params.weights_of(sd) == (sd, "(file)")


def test_data_parallel_prefix_is_ignored():
    per = count_params.count({"module.backbone.w": torch.zeros(3)})
    assert per == {"backbone": 3}
