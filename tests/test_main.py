"""Test main.py (dự đoán một tin nhắn). Dùng tin tự đặt, không đọc dữ liệu."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

MODELS = os.path.join(ROOT, "models")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, "threshold.json")),
                                reason="chưa có models/")

import main  # noqa: E402

TEXTS = ["Tài khoản của bạn bị khóa, bấm vào link để xác minh ngay",
         "Khuyến mãi 50% cho mọi đơn hàng hôm nay",
         "Mai 7h họp lớp nhé",
         ""]


@pytest.fixture(scope="module")
def m():
    return main.load_models()


def test_predict_shapes(m):
    res = main.predict(TEXTS, m)
    assert set(res) == set(main.MODEL_NAMES)
    C = m["cost"]
    for r in res.values():
        P = r["proba"]
        assert P.shape == (len(TEXTS), 3)
        assert np.all(np.isfinite(P)) and np.allclose(P.sum(axis=1), 1)
        assert np.array_equal(r["pred"], (P @ C).argmin(axis=1))
        assert r["fraud_alert"].shape == (len(TEXTS),)
        if r["threshold"] is not None:
            assert np.array_equal(r["fraud_alert"], P[:, 0] >= r["threshold"])


def test_single_model_and_format(m):
    res = main.predict(TEXTS[:1], m, models=["svm"])
    assert list(res) == ["svm"]
    s = main.format_result(res)
    assert "Kết luận (svm)" in s and TEXTS[0] not in s       # không in lại nội dung tin


def test_cli(capsys):
    assert main.main(["--model", "softmax", "Mai 7h họp lớp nhé"]) == 0
    assert "Kết luận (softmax)" in capsys.readouterr().out
