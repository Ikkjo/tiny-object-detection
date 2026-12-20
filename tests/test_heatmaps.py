import json
import os

import numpy as np

from baselines.heatmaps import crop_to_image, peaks_3x3, save_internals


def test_crop_removes_centernet_padding():
    # CenterNet --keep_res pads 800 px to 832 and centres the image:
    # 16 px border = 4 cells at stride 4
    maps = np.zeros((1, 208, 208), np.float32)
    maps[0, 4, 4] = 1.0
    out = crop_to_image(maps, x0=16, y0=16, width=800, height=800, stride=4)
    assert out.shape == (1, 200, 200)
    assert out[0, 0, 0] == 1.0


def test_crop_rounds_outwards():
    maps = np.zeros((2, 10, 10), np.float32)
    out = crop_to_image(maps, x0=2, y0=0, width=9, height=8, stride=4)
    assert out.shape == (2, 2, 3)   # cols 0..2 cover x 2..11; rows 0..1


def test_single_peak():
    maps = np.zeros((1, 5, 5), np.float32)
    maps[0, 2, 3] = 0.9
    maps[0, 2, 2] = 0.5
    peaks = peaks_3x3(maps, min_score=0.1)
    assert peaks.tolist() == [[0, 2, 3, np.float32(0.9)]]


def test_plateau_keeps_both_like_centernet():
    maps = np.zeros((1, 3, 4), np.float32)
    maps[0, 1, 1] = maps[0, 1, 2] = 0.6
    peaks = peaks_3x3(maps, min_score=0.1)
    assert [(int(p[1]), int(p[2])) for p in peaks] == [(1, 1), (1, 2)]


def test_border_peak_and_threshold():
    maps = np.zeros((2, 4, 4), np.float32)
    maps[1, 0, 0] = 0.3
    maps[0, 3, 3] = 0.05
    peaks = peaks_3x3(maps, min_score=0.1)
    assert peaks[:, :3].astype(int).tolist() == [[1, 0, 0]]


def test_no_peaks_gives_empty_array():
    assert peaks_3x3(np.zeros((1, 3, 3), np.float32), 0.1).shape == (0, 4)


def test_save_internals_round_trip(tmp_path):
    hm = np.random.default_rng(0).random((2, 6, 7)).astype(np.float32)
    peaks = peaks_3x3(hm, 0.5)
    save_internals(str(tmp_path), 42, {"hm": hm}, {"hm": peaks},
                   {"channels": [3, 9], "stride": 4})
    data = np.load(os.path.join(tmp_path, "42.npz"))
    assert data["hm"].dtype == np.float16
    assert np.allclose(data["hm"], hm, atol=1e-3)
    assert np.allclose(data["hm_peaks"], peaks, atol=1e-3)
    assert json.loads(str(data["meta"]))["channels"] == [3, 9]
    assert os.path.exists(os.path.join(tmp_path, "42_hm.png"))
