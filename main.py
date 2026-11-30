"""Dự đoán nhãn cho một tin nhắn bằng các mô hình đã huấn luyện ở D4 (giao diện dòng lệnh).

Chạy:
    python main.py                      # nhập tin nhắn liên tục, Enter trên dòng trống để thoát
    python main.py "nội dung tin nhắn"  # dự đoán một tin rồi thoát
    python main.py --model svm "..."    # chỉ dùng một mô hình (softmax | naive_bayes | svm | all)

Pipeline (giống D1 → D5):
    mask.mask_text (che SĐT, STK, tên, OTP...) → preprocess.process_text → TF-IDF (models/tfidf_*.pkl)
    → điểm của mô hình → bộ hiệu chuẩn (models/calibrators.pkl) → xác suất p (K,)
    → nhãn = argmin_j Σ_i C[i, j]·p_i (ma trận chi phí trong models/threshold.json)
    → cảnh báo lừa đảo nếu p(lua_dao) ≥ ngưỡng FPR 1% của mô hình đó.

Không lưu, không ghi log nội dung tin nhắn, không truy cập đường link trong tin.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from core import LABELS  # noqa: E402
from mask import mask_text  # noqa: E402
from preprocess import process_text, transform_tfidf  # noqa: E402
from softmax import SoftmaxRegression  # noqa: E402

MODEL_NAMES = ["softmax", "naive_bayes", "svm"]
TEN_LOP = {"lua_dao": "LỪA ĐẢO", "rac": "RÁC", "hop_le": "HỢP LỆ"}


def load_models(model_dir: Path = ROOT / "models") -> dict:
    """Nạp TF-IDF, 3 mô hình, bộ hiệu chuẩn và threshold.json từ model_dir."""
    def pkl(name):
        with open(model_dir / f"{name}.pkl", "rb") as f:
            return pickle.load(f)

    with open(model_dir / "threshold.json", encoding="utf-8") as f:
        thr = json.load(f)
    if thr["labels"] != LABELS:
        raise ValueError(f"threshold.json có thứ tự nhãn {thr['labels']} khác core.LABELS {LABELS}")
    return {
        "vec_word": pkl("tfidf_word"), "vec_char": pkl("tfidf_char"),
        "softmax": SoftmaxRegression.load(model_dir / "softmax.npz"),
        "naive_bayes": pkl("naive_bayes"), "svm": pkl("svm"),
        "calibrators": pkl("calibrators"),
        "cost": np.asarray(thr["cost_matrix"], dtype=float),
        "threshold": thr,
    }


def _scores(m: dict, name: str, X) -> np.ndarray:
    """Điểm (n, K) đưa vào bộ hiệu chuẩn, theo RULES.md."""
    if name == "naive_bayes":
        return m["naive_bayes"].predict_log_proba(X)
    return m[name].decision_function(X)


def predict(texts, m: dict, models=MODEL_NAMES) -> dict:
    """Dự đoán cho danh sách tin nhắn.

    texts: list (n,) str; m: kết quả load_models; models: tên mô hình cần dùng.
    Trả về dict {tên mô hình: {"proba": (n, K) xác suất đã hiệu chuẩn,
                               "pred": (n,) int theo quy tắc chi phí tối thiểu,
                               "fraud_alert": (n,) bool, p(lua_dao) ≥ ngưỡng FPR 1%,
                               "threshold": float hoặc None}}.
    """
    import pandas as pd
    rows = [process_text(mask_text(t)) for t in texts]   # che giống dữ liệu huấn luyện (D1)
    X = transform_tfidf(m["vec_word"], m["vec_char"], pd.DataFrame(rows))
    out = {}
    for name in models:
        P = m["calibrators"][name].predict_proba(_scores(m, name, X))
        t = m["threshold"]["models"][name]["threshold"]
        out[name] = {
            "proba": P,
            "pred": (P @ m["cost"]).argmin(axis=1),
            "fraud_alert": P[:, 0] >= t if t is not None else np.zeros(len(P), dtype=bool),
            "threshold": t,
        }
    return out


def format_result(res: dict, i: int = 0) -> str:
    """Bảng kết quả cho tin thứ i (không in lại nội dung tin)."""
    lines = [f"{'Mô hình':<12}" + "".join(f"{l:>9}" for l in LABELS)
             + f"  {'Dự đoán':<9}  Cảnh báo lừa đảo (ngưỡng FPR 1%)"]
    for name, r in res.items():
        p = r["proba"][i]
        t = r["threshold"]
        canh_bao = ("CÓ" if r["fraud_alert"][i] else "không") + (
            f" (p = {p[0]:.3f}, ngưỡng {t:.3f})" if t is not None else " (không có ngưỡng)")
        lines.append(f"{name:<12}" + "".join(f"{v:>9.3f}" for v in p)
                     + f"  {LABELS[r['pred'][i]]:<9}  {canh_bao}")
    chinh = "softmax" if "softmax" in res else next(iter(res))
    lines.append(f"\n=> Kết luận ({chinh}): {TEN_LOP[LABELS[res[chinh]['pred'][i]]]}")
    return "\n".join(lines)


def main(argv=None) -> int:
    for s in (sys.stdin, sys.stdout):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Dự đoán nhãn tin nhắn: lua_dao / rac / hop_le")
    ap.add_argument("text", nargs="*", help="nội dung tin nhắn (bỏ trống để nhập liên tục)")
    ap.add_argument("--model", choices=MODEL_NAMES + ["all"], default="all")
    args = ap.parse_args(argv)
    models = MODEL_NAMES if args.model == "all" else [args.model]

    print("Đang nạp mô hình...", flush=True)
    m = load_models()

    if args.text:
        print(format_result(predict([" ".join(args.text)], m, models)))
        return 0

    print("Nhập tin nhắn rồi nhấn Enter (dòng trống để thoát).")
    while True:
        try:
            text = input("\nTin nhắn> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        print(format_result(predict([text], m, models)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
