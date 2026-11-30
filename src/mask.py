"""[D1] Che thông tin cá nhân trong tin nhắn (Kiên).

Đọc file lô data/raw/<tên>_<ngày>.csv (cột text, date, nguon, label — RULES.md), che rồi THÊM dòng vào
data/masked/messages_masked_v2.csv (cột id, text, date, nguon, reviewed = 0, label).

Thẻ sinh ra (preprocess.py đọc đúng các thẻ này):
    [EMAIL]  địa chỉ email
    [OTP]    mã 4–8 chữ số đứng sau "OTP" / "mã xác thực" / "mã xác nhận" / "mật khẩu"... (≤ 30 ký tự)
    [CODE]   mã giao dịch: sau "mã GD", "mã giao dịch", "ref"...; hoặc chuỗi IN HOA lẫn chữ và ≥ 3 chữ số
    [MONEY]  số tiền: số + đơn vị (đ, vnd, k, tr, triệu, nghìn...) hoặc "VND" + số
    [DATE]   ngày: dd/mm, dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy, yyyy-mm-dd
    [TIME]   giờ: hh:mm, 7h, 7h30, 15 phút, 24 giờ
    [POINT]  điểm thưởng: số + "điểm" / "Viettel++" / "point", hoặc sau "điểm thưởng"
    [NUMBER] dãy số còn lại có ≥ 4 chữ số (SĐT, số tài khoản, số thẻ, tổng đài...), kể cả có dấu cách/chấm/gạch
    [NAME]   họ tên: họ phổ biến + 1–3 chữ viết hoa đầu; sau "anh/chị/ông/bà..." hoặc "người nhận:",
             "chủ tài khoản", "ND:" + chữ IN HOA
Không che đường link (preprocess.py đổi thành [LINK]); chữ số nằm trong link được giữ nguyên.
Chỉ dùng quy tắc cố định. Che bằng quy tắc không bao giờ hoàn hảo → vẫn phải rà soát thủ công (README D1).

Chạy: python src/mask.py data/raw/<tên>_<ngày>.csv --prefix COM
Không in nội dung tin ra màn hình (RULES.md).
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

TAGS = ["EMAIL", "OTP", "CODE", "MONEY", "DATE", "TIME", "POINT", "NUMBER", "NAME"]
MASKED_COLS = ["id", "text", "date", "nguon", "reviewed", "label"]
RAW_COLS = ["text", "date", "nguon", "label"]

_B = r"(?<![\w])"          # đầu "từ" (không dính chữ/số phía trước)
_E = r"(?![\w])"           # cuối "từ"
_DIGITS = r"\d(?:[\s.\-]?\d)"   # dãy số có thể cách bằng dấu cách / chấm / gạch

# ---------------------------------------------------------------------------
# Biểu thức chính quy (áp theo thứ tự trong RULES_ORDER)
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(?:https?://|hxxps?://|www\.)\S+|(?<![\w@])(?:[a-z0-9\-]+\.)+"
                     r"(?:com|vn|net|org|info|top|vip|xyz|cc|icu|club|online|shop|site|link|me|io)"
                     r"(?:/\S*)?", re.I)
_EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_OTP_RE = re.compile(
    r"((?:otp|mã xác thực|ma xac thuc|mã xác nhận|ma xac nhan|mã kích hoạt|ma kich hoat|"
    r"mật khẩu|mat khau|verification code|mã bảo mật|ma bao mat)[^\d\n]{0,30}?)"
    + _B + r"(\d{4,8})" + _E, re.I)
_CODE_KW_RE = re.compile(
    r"((?:mã gd|ma gd|mã giao dịch|ma giao dich|mgd|ref|số tham chiếu|so tham chieu|mã đơn|ma don|"
    r"mã vận đơn|ma van don|mã hồ sơ|ma ho so)\s*[:.]?\s*)" + _B
    + r"((?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{4,})" + _E, re.I)   # mã phải chứa chữ số
# Chuỗi IN HOA lẫn chữ + ≥ 3 chữ số, dài ≥ 8 (mã GD); bỏ dung lượng kiểu 2048MB
_CODE_RE = re.compile(_B + r"(?=[A-Z0-9\-]*[A-Z])(?=(?:[A-Z\-]*\d){3})(?![0-9]+(?:MB|GB|KB)" + _E + r")"
                      r"[A-Z0-9][A-Z0-9\-]{7,}" + _E)
_MONEY_RE = re.compile(
    _B + r"(?:(?:vnd|vnđ|usd|\$)\s?\d[\d.,]*|\d[\d.,]*\s?"
    r"(?:vnđ|vnd|đồng|dong|đ|d|₫|k|tr|triệu|trieu|tỷ|ty|nghìn|nghin|ngàn|ngan|usd))" + _E, re.I)
# Ngày phải có năm (tránh "24/7", khoảng "30-45"); riêng "ngày dd/mm" thì không cần năm
_DATE_RE = re.compile(
    _B + r"(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}([/\-.])\d{1,2}\1(?:\d{4}|\d{2})|"
    r"(?<=(?i:ngày|ngay) )\d{1,2}/\d{1,2})" + _E)
_TIME_RE = re.compile(
    _B + r"(?:\d{1,2}:\d{2}(?::\d{2})?|\d{1,2}h(?:\d{2})?|\d+\s?(?:phút|phut|giờ|gio|tiếng|tieng|giây|giay))"
    + _E, re.I)
_POINT_RE = re.compile(_B + r"\d[\d.,]*(?=\s?(?:điểm|diem|viettel\+\+|point|pts)" + r"(?![\w]))", re.I)
_POINT_KW_RE = re.compile(r"((?:điểm thưởng|diem thuong)\s*(?:là|la|:)?\s*)" + _B + r"(\d[\d.,]*)" + _E,
                          re.I)
# ≥ 4 chữ số liền, hoặc ≥ 7 chữ số có dấu cách/chấm/gạch (SĐT "0912 345 678");
# không che "50.000", "30-45", "11.11"
_NUMBER_RE = re.compile(_B + r"(?:\+?\d{4,}|\+?" + _DIGITS + r"{6,})" + _E)

# Họ tên
_UP = "A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_LO = "a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
_TITLE = rf"[{_UP}][{_LO}]+"                      # Viết Hoa Đầu
_CAP = rf"{_TITLE}|[{_UP}]{{2,}}"                  # Viết Hoa Đầu hoặc IN HOA
_SP = r"[ \t]+"                                    # tên không kéo sang dòng khác
# Họ có dấu, viết hoa đầu: dấu thanh giúp phân biệt với từ thường
_SURNAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi",
             "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Đinh", "Đào", "Trịnh", "Trương", "Lâm",
             "Tạ", "Lưu", "Quách", "Lương", "Vương", "Kiều", "Triệu"]
# Họ còn nhận ra được khi bỏ dấu / IN HOA (không trùng từ thường như "do", "dang", "ly", "ho", "mai")
_SURNAMES_PLAIN = ["Nguyễn", "Phạm", "Hoàng", "Huỳnh", "Ngô", "Dương", "Trịnh", "Trương", "Quách",
                   "Vương", "Triệu"]


def _strip(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn").replace("Đ", "D").replace("đ", "d")


_SURNAME_ALT = sorted(set(_SURNAMES) | {x for s in _SURNAMES_PLAIN
                                        for x in (s.upper(), _strip(s), _strip(s).upper())},
                      key=len, reverse=True)
_NAME_RE = re.compile(_B + r"(?:" + "|".join(_SURNAME_ALT) + r")(?:" + _SP + r"(?:" + _CAP + r")){1,3}"
                      + _E)
# Từ thường hay đứng sau họ / sau từ khóa nhưng cho thấy không phải tên người (so sánh sau khi bỏ dấu, viết thường)
_NAME_STOP = {"trong", "ky", "ki", "tro", "so", "tai", "khoan", "cuoc", "ngay", "thanh", "toan", "hoa",
              "don", "cty", "cong", "cp", "chuyen", "tien", "nap", "thue", "bao", "dich", "vu", "data",
              "luu", "luong", "goi", "tiet", "the", "ngan", "hang", "tnhh"}
# Chỉ phần từ khóa không phân biệt hoa/thường ((?i:...)); phần tên BẮT BUỘC viết hoa.
# Xưng hô (có dấu, không viết IN HOA) + tên Viết Hoa Đầu: "anh Tuấn", "chị Lan Anh"
_HONOR_RE = re.compile(
    r"((?<![\w])(?:[Aa]nh|[Cc]hị|[Ee]m|[Ôô]ng|[Bb]à|[Cc]ô|[Cc]hú|[Bb]ác|[Bb]ạn)" + _SP + r")"
    r"((?:" + _TITLE + r")(?:" + _SP + r"(?:" + _TITLE + r")){0,2})" + _E)
_NAME_KW_RE = re.compile(
    r"((?<![\w])(?i:người nhận|nguoi nhan|người gửi|nguoi gui|chủ tài khoản|chu tai khoan|chủ tk|"
    r"chu tk|ctk|tên tài khoản|ten tai khoan|tên tk|ten tk|họ và tên|ho va ten|họ tên|ho ten|nd)"
    r"[ \t]*[:\-]?[ \t]*)((?:" + _CAP + r")(?:" + _SP + r"(?:" + _CAP + r")){1,3})" + _E)
# Chữ viết hoa hay gặp sau "anh/chị/bạn" nhưng không phải tên (so sánh sau khi bỏ dấu, viết thường)
_NOT_NAME = {"oi", "va", "da", "co", "khong", "cho", "chi", "anh", "em", "hay", "vui", "long", "nhe",
             "a", "la", "quy", "khach", "vua", "duoc", "se", "can", "nhan", "o", "viet", "giang", "zalo",
             "telegram", "facebook", "shopee", "lazada", "laz", "tiktok", "momo", "viettel", "vietcombank",
             "techcombank", "mb", "bidv", "agribank", "tpbank", "vpbank", "apple", "google", "grab"}
# Địa danh bắt đầu bằng chữ trùng họ / xưng hô: không che
_NAME_EXCEPT = re.compile(
    r"h[ồo] ch[íi] minh|ch[íi] minh|h[àa] n[ộo]i|h[àa] (?:giang|t[ĩi]nh|nam)|cao b[ằa]ng|"
    r"l[âa]m [đd][ồo]ng|th[áa]i (?:b[ìi]nh|nguy[êe]n)|phan thi[ếe]t|phan rang|tr[ầa]n ph[úu]|"
    r"l[êe] l[ợo]i|nguy[ễe]n (?:hu[ệe]|tr[ãa]i|du)|[đd][ắa]k|b[ắa]c (?:ninh|giang|k[ạa]n|li[êe]u)|vi[ệe]t nam", re.I)


def _plain(w):
    return _strip(w).lower()


def _sub_name(m):
    words = m.group(0).split()
    if _NAME_EXCEPT.search(m.group(0)) or any(_plain(w) in _NAME_STOP for w in words[1:]):
        return m.group(0)
    return "[NAME]"


def _sub_honor(m):
    if _plain(m.group(2).split()[0]) in _NOT_NAME or _NAME_EXCEPT.search(m.group(2)):
        return m.group(0)
    return m.group(1) + "[NAME]"


def _sub_name_kw(m):
    words = m.group(2).split()
    if any(_plain(w) in _NAME_STOP for w in words):
        return m.group(0)
    # sau "ND:" chỉ che khi là chữ IN HOA (tên người chuyển khoản), tránh che nội dung thường
    if m.group(1).strip(" \t:-").lower() == "nd" and not all(w.isupper() for w in words):
        return m.group(0)
    return m.group(1) + "[NAME]"


# (tên thẻ, regex, hàm thay) theo thứ tự: cụ thể trước, chung sau
RULES_ORDER = [
    ("EMAIL", _EMAIL_RE, lambda m: "[EMAIL]"),
    ("OTP", _OTP_RE, lambda m: m.group(1) + "[OTP]"),
    ("CODE", _CODE_KW_RE, lambda m: m.group(1) + "[CODE]"),
    ("CODE", _CODE_RE, lambda m: "[CODE]"),
    ("MONEY", _MONEY_RE, lambda m: "[MONEY]"),
    ("DATE", _DATE_RE, lambda m: "[DATE]"),
    ("TIME", _TIME_RE, lambda m: "[TIME]"),
    ("POINT", _POINT_KW_RE, lambda m: m.group(1) + "[POINT]"),
    ("POINT", _POINT_RE, lambda m: "[POINT]"),
    ("NUMBER", _NUMBER_RE, lambda m: "[NUMBER]"),
    ("NAME", _NAME_KW_RE, _sub_name_kw),
    ("NAME", _NAME_RE, _sub_name),
    ("NAME", _HONOR_RE, _sub_honor),
]


def _mask_segment(seg: str, counts: Counter | None) -> str:
    for tag, rx, fn in RULES_ORDER:
        if counts is None:
            seg = rx.sub(fn, seg)
        else:
            seg, n = rx.subn(fn, seg)
            counts[tag] += n
    return seg


def mask_text(text, counts: Counter | None = None) -> str:
    """Che một tin nhắn. text: str (NaN/None → "") → str đã che (NFC).

    Đường link giữ nguyên (kể cả chữ số bên trong). counts: Counter tùy chọn, cộng số lần
    áp dụng mỗi quy tắc (số lần thay thế, có thể gồm cả lần giữ nguyên của quy tắc NAME).
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    out, last = [], 0
    for m in _URL_RE.finditer(text):
        out.append(_mask_segment(text[last:m.start()], counts))
        out.append(m.group(0))
        last = m.end()
    out.append(_mask_segment(text[last:], counts))
    return "".join(out)


def _next_ids(existing: pd.Series, prefix: str, n: int) -> list[str]:
    """n id mới dạng PREFIX_001, tiếp nối số lớn nhất đang có của prefix này."""
    nums = existing.astype(str).str.extract(rf"^{re.escape(prefix)}_(\d+)$")[0].dropna().astype(int)
    start = (nums.max() if len(nums) else 0) + 1
    width = max(3, len(str(start + n - 1)))
    return [f"{prefix}_{i:0{width}d}" for i in range(start, start + n)]


def mask_file(raw_path: Path, out_path: Path, prefix: str) -> tuple[pd.DataFrame, Counter]:
    """Che file raw và thêm vào out_path. Trả về (các dòng mới, số lần áp dụng mỗi thẻ)."""
    raw = pd.read_csv(raw_path, encoding="utf-8-sig", dtype=str)
    missing = [c for c in RAW_COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"file raw thiếu cột {missing} (cần {RAW_COLS}, xem RULES.md)")
    old = (pd.read_csv(out_path, encoding="utf-8-sig", dtype=str) if out_path.exists()
           else pd.DataFrame(columns=MASKED_COLS))
    counts = Counter()
    new = pd.DataFrame({
        "id": _next_ids(old["id"], prefix, len(raw)),
        "text": [mask_text(t, counts) for t in raw["text"]],
        "date": raw["date"], "nguon": raw["nguon"], "reviewed": "0", "label": raw["label"],
    })
    pd.concat([old[MASKED_COLS], new], ignore_index=True).to_csv(out_path, index=False, encoding="utf-8-sig")
    return new, counts


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="D1: che file raw → thêm vào messages_masked_v2.csv")
    ap.add_argument("raw", type=Path, help="data/raw/<tên>_<ngày>.csv")
    ap.add_argument("--out", type=Path, default=root / "data" / "masked" / "messages_masked_v2.csv")
    ap.add_argument("--prefix", default="NEW", help="tiền tố id, ví dụ COM, SYN, NEW (mặc định NEW)")
    args = ap.parse_args(argv)
    new, counts = mask_file(args.raw, args.out, args.prefix)
    # chỉ in thống kê, không in nội dung tin
    print(f"Đã thêm {len(new)} tin ({new.id.iloc[0]} … {new.id.iloc[-1]}) vào {args.out}, reviewed = 0")
    print("Số chỗ đã che:", {t: counts[t] for t in TAGS})
    print("Nhớ rà soát thủ công trước khi đặt reviewed = 1 và xóa file raw.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
