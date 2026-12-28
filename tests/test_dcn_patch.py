import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import torch.nn.functional as F  # noqa: E402

PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "patches",
                    "centernet_dcn_v2.py")


def load():
    spec = importlib.util.spec_from_file_location("dcn", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parameter_names_match_checkpoints():
    m = load().DCN(4, 6, kernel_size=3, stride=1, padding=1)
    assert set(m.state_dict()) == {"weight", "bias", "conv_offset_mask.weight",
                                   "conv_offset_mask.bias"}


def test_zero_offsets_give_half_masked_conv():
    torch.manual_seed(0)
    m = load().DCN(4, 6, kernel_size=3, stride=1, padding=1)
    x = torch.randn(2, 4, 9, 9)
    # offset conv is zero-initialised: offsets 0, mask sigmoid(0) = 0.5
    expected = 0.5 * F.conv2d(x, m.weight, None, 1, 1) + m.bias.view(1, -1, 1, 1)
    assert torch.allclose(m(x), expected, atol=1e-5)


def test_offset_layout_is_dy_dx_interleaved():
    torch.manual_seed(0)
    m = load().DCNv2(3, 5, kernel_size=3, stride=1, padding=1)
    x = torch.randn(1, 3, 8, 8)
    offset = torch.zeros(1, 18, 8, 8)
    offset[:, 1::2] = 1.0                    # dx = +1 for every kernel point
    mask = torch.ones(1, 9, 8, 8)
    shifted = torch.zeros_like(x)
    shifted[..., :-1] = x[..., 1:]
    expected = F.conv2d(shifted, m.weight, m.bias, 1, 1)
    out = m(x, offset, mask)
    # column 0 differs only because conv pads with zeros where DCN reads x[0]
    assert torch.allclose(out[..., 1:], expected[..., 1:], atol=1e-5)
