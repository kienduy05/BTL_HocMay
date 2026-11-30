"""Test mask.py: nhiều dạng SĐT / STK / tên / OTP / mã GD / tiền / ngày / giờ / điểm / email.

Mọi tin trong file này là tin TỰ ĐẶT (số, tên giả), không lấy từ dữ liệu thật.
Rà soát thủ công phát hiện chỗ sót thì thêm mẫu vào đây (README D1).
"""

import os
import sys
from collections import Counter

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mask import mask_file, mask_text  # noqa: E402


@pytest.mark.parametrize("text, tag", [
    ("Goi ngay 0912345678 de nhan qua", "[NUMBER]"),
    ("Lien he 0912 345 678", "[NUMBER]"),
    ("Hotline 0912.345.678", "[NUMBER]"),
    ("Hotline: 091-234-5678", "[NUMBER]"),
    ("SĐT +84912345678", "[NUMBER]"),
    ("CSKH 18001090", "[NUMBER]"),
    ("STK 1903 4567 8901 2345 Techcombank", "[NUMBER]"),
    ("So the 4111 1111 1111 1111", "[NUMBER]"),
    ("Ma OTP cua ban la 482913, khong chia se", "[OTP]"),
    ("Mã xác thực: 5521 có hiệu lực 5 phút", "[OTP]"),
    ("Mã GD: FT26150ABCD12", "[CODE]"),
    ("Ma gd 123456789.", "[CODE]"),
    ("Chuyen tien thanh cong ref FT2615047731", "[CODE]"),
    ("Ban nhan duoc 500.000d", "[MONEY]"),
    ("Phi 5.000 VND/ngay", "[MONEY]"),
    ("Thưởng 2 triệu đồng", "[MONEY]"),
    ("Chi 50k", "[MONEY]"),
    ("Han chot 15/06/2026", "[DATE]"),
    ("Ngay 2026-06-15", "[DATE]"),
    ("Hop luc 07:30 nhe", "[TIME]"),
    ("Hieu luc trong 5 phut", "[TIME]"),
    ("Mo cua tu 8h30", "[TIME]"),
    ("Cong them 500 diem Viettel++", "[POINT]"),
    ("Diem thuong la 1200", "[POINT]"),
    ("Email: nguyenvana@gmail.com", "[EMAIL]"),
    ("Nguyễn Văn An đã chuyển khoản", "[NAME]"),
    ("Gui NGUYEN VAN AN", "[NAME]"),
    ("Pham Thi Binh nhan tien", "[NAME]"),
    ("Trần Thị Bình nhận tiền", "[NAME]"),
    ("chủ TK Lê Hùng", "[NAME]"),
    ("Giao hang ngay 15/06", "[DATE]"),
    ("Người nhận: Đoàn Minh Khôi", "[NAME]"),
    ("ND: DOAN MINH KHOI chuyen tien", "[NAME]"),
    ("Chào anh Tuấn, hàng đã giao", "[NAME]"),
])
def test_masks(text, tag):
    out = mask_text(text)
    assert tag in out, out


@pytest.mark.parametrize("text, secret", [
    ("Goi ngay 0912345678 de nhan qua", "0912345678"),
    ("STK 1903 4567 8901 2345", "8901"),
    ("Ma OTP cua ban la 482913", "482913"),
    ("Nguyễn Văn An đã chuyển khoản", "Văn An"),
    ("Email: nguyenvana@gmail.com", "nguyenvana"),
])
def test_secret_removed(text, secret):
    assert secret not in mask_text(text)


@pytest.mark.parametrize("text", [
    "Truy cap https://vcb-xacminh.top/abc123456 de mo khoa",
    "Vao www.shop123456.vn ngay",
])
def test_link_digits_kept(text):
    out = mask_text(text)
    url = text.split()[2] if text.startswith("Truy") else text.split()[1]
    assert url in out


@pytest.mark.parametrize("text", [
    "Ban o Hà Nội hay TP Hồ Chí Minh?",
    "Mai 7h họp lớp nhé",                 # "Mai" là họ nhưng không có chữ hoa theo sau
    "Soan DK gui 191",                    # số 3 chữ số giữ nguyên
    "V1etc0mbank thong bao",              # biến thể thương hiệu (chữ thường lẫn số) không phải mã GD
    "Chào anh, em là nhân viên",
    # các ca che nhầm đã gặp khi chạy lại trên dữ liệu đã che
    "Goi 5GVS12 duoc 2048MB data",
    "Ho tro 24/7, giam 30-45% tu 10-20 ngay",
    "Gia chi 50.000 trong ngay 11.11",
    "DO CAO va MAI THANG",
    "Dang Ky ngay, Tran Trong cam on",
    "Ket ban Zalo voi bạn Zalo, giao tai Bac Ninh",
    "XU LY TAI KHOAN KHONG HOP LE, HO SO",
    "ND: THANH TOAN HOA DON",
    "Ma don hang dang duoc giao",
])
def test_not_masked(text):
    out = mask_text(text)
    assert "[NAME]" not in out and "[CODE]" not in out and "[NUMBER]" not in out, out


def test_nan_and_counts():
    assert mask_text(None) == "" and mask_text(float("nan")) == ""
    c = Counter()
    mask_text("Goi 0912345678 hoac 0987654321, OTP 1234", c)
    assert c["NUMBER"] == 2 and c["OTP"] == 1


def test_mask_file_appends(tmp_path):
    raw = tmp_path / "kien_2026-11-30.csv"
    pd.DataFrame({"text": ["Goi 0912345678", "Mai 7h họp lớp nhé"], "date": ["2026-11-30"] * 2,
                  "nguon": ["tinh_nguyen"] * 2, "label": ["", ""]}).to_csv(raw, index=False)
    out = tmp_path / "masked.csv"
    pd.DataFrame({"id": ["NEW_007"], "text": ["x"], "date": [""], "nguon": [""], "reviewed": ["1"],
                  "label": ["rac"]}).to_csv(out, index=False, encoding="utf-8-sig")
    new, counts = mask_file(raw, out, "NEW")
    assert list(new.id) == ["NEW_008", "NEW_009"]
    d = pd.read_csv(out, encoding="utf-8-sig", dtype=str)
    assert list(d.columns) == ["id", "text", "date", "nguon", "reviewed", "label"]
    assert len(d) == 3 and list(d.reviewed) == ["1", "0", "0"]
    assert "0912345678" not in d.text.str.cat()


def test_mask_file_missing_column(tmp_path):
    raw = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["a"]}).to_csv(raw, index=False)
    with pytest.raises(ValueError):
        mask_file(raw, tmp_path / "o.csv", "NEW")
