"""Day 43 MLP 测试：形状、参数量、训练收敛、非线性对照。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))

from day43_mlp import MLP, LinearClassifier, count_params, make_data, run_comparison


def test_mlp_output_shape_is_logits():
    model = MLP()
    out = model(torch.randn(5, 2))
    assert out.shape == (5, 2)  # (batch, 类别数)，未做 softmax


def test_param_count():
    # 2*16+16 + 16*16+16 + 16*2+2 = 48 + 272 + 34 = 354
    assert count_params(MLP()) == 354
    assert count_params(LinearClassifier()) == 6  # 2*2+2


def test_data_split_and_standardization():
    X_train, y_train, X_test, y_test = make_data()
    assert X_train.shape == (750, 2) and X_test.shape == (250, 2)
    assert y_train.dtype == torch.long  # CrossEntropyLoss 要求类别是 long
    assert abs(X_train.mean().item()) < 0.05  # 训练集已标准化到均值≈0


def test_mlp_beats_linear_on_moons():
    result = run_comparison()
    mlp, linear = result["mlp"], result["linear"]
    assert mlp["test_acc"] > 0.90          # 月牙数据 MLP 应轻松过 90%
    assert mlp["test_acc"] > linear["test_acc"] + 0.05  # 直线边界明显吃亏
    assert mlp["history"][-1]["loss"] < mlp["history"][0]["loss"]  # 损失在降


def test_training_is_deterministic():
    a = run_comparison()
    b = run_comparison()
    assert a["mlp"]["test_acc"] == b["mlp"]["test_acc"]
    assert a["mlp"]["final_loss"] == b["mlp"]["final_loss"]
