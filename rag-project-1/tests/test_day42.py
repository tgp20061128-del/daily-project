"""Day 42: PyTorch 张量 + autograd 测试。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "notebooks"))

from day42_pytorch import (  # noqa: E402
    autograd_demo,
    autograd_vector_demo,
    fit_line_autograd,
    fit_line_hand_grad,
    grad_accumulation_demo,
    tensor_basics,
)


def test_tensor_shapes():
    t = tensor_basics()
    assert tuple(t["a"].shape) == (2, 3)
    assert tuple(t["reshaped"].shape) == (2, 3)
    assert tuple(t["transposed"].shape) == (3, 2)
    assert tuple(t["squeezed"].shape) == (3,)
    assert tuple(t["unsqueezed"].shape) == (1, 3)


def test_broadcasting():
    t = tensor_basics()
    assert t["broadcasted"].tolist() == [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]
    assert t["outer"].tolist() == [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]


def test_indexing():
    t = tensor_basics()
    assert t["row"].tolist() == [1.0, 2.0, 3.0]
    assert t["col"].tolist() == [2.0, 5.0]
    assert t["mask_pick"].tolist() == [4.0, 5.0, 6.0]


def test_matmul_vs_elementwise():
    t = tensor_basics()
    assert t["matmul"].tolist() == [[14.0, 32.0], [32.0, 77.0]]
    assert t["elementwise"].tolist() == [[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]


def test_autograd_scalar():
    r = autograd_demo()
    assert r["y"] == 10.0
    assert r["grad"] == 7.0  # 2x+3 @ x=2


def test_autograd_vector_matches_hand():
    r = autograd_vector_demo()
    assert torch.allclose(r["grad"], r["hand"])
    assert r["grad"].tolist() == [2.0, 1.0, 24.0]


def test_fit_line_converges_to_truth():
    r = fit_line_autograd()
    assert abs(r["w"] - 2.0) < 0.01
    assert abs(r["b"] - 1.0) < 0.01
    assert r["loss_last"] < r["loss_first"] * 0.001


def test_autograd_matches_hand_grad_fit():
    auto = fit_line_autograd()
    hand = fit_line_hand_grad()
    assert abs(auto["w"] - hand["w"]) < 1e-5
    assert abs(auto["b"] - hand["b"]) < 1e-5


def test_grad_accumulation_and_zero():
    r = grad_accumulation_demo()
    assert r["first"] == 6.0
    assert r["second"] == 12.0       # 不清零就累积
    assert r["after_zero"] == 6.0    # zero_ 后恢复


def test_no_grad_blocks_tracking():
    x = torch.tensor(2.0, requires_grad=True)
    with torch.no_grad():
        y = x ** 2
    assert not y.requires_grad
