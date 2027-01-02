import csv
import re
from pathlib import Path
from typing import Literal
from bs4 import BeautifulSoup

EXTRACTED_CSV = Path("extracted.csv")

# Tách rõ 3 nhóm cột để không bao giờ lẫn tên cột giữa normal và special
COMMON_FIELDS = (
    "Số CCCD",
    "Họ và tên",
    "Ngày sinh",
)

NORMAL_FIELDS = (
    "Điểm xét TN MAX",
    "Tổ hợp xét TN",
    "HSA 2026",
    "Quy đổi HSA",
    "Tổ hợp xét HSA",
    "SAT",
    "Quy đổi SAT",
    "IELTS",
    "Quy đổi IELTS",
    "ƯTXT",
    "ĐKNV xét tuyển",
)

SPECIAL_FIELDS = (
    "Điểm xét",
    "Kết quả",
    "NV trúng tuyển",
    "MC cần nộp",
)

# Kiểm tra ngay khi import để đảm bảo 3 nhóm cột không trùng nhau
assert not (set(COMMON_FIELDS) & set(NORMAL_FIELDS)), "COMMON_FIELDS trùng NORMAL_FIELDS"
assert not (set(COMMON_FIELDS) & set(SPECIAL_FIELDS)), "COMMON_FIELDS trùng SPECIAL_FIELDS"
assert not (set(NORMAL_FIELDS) & set(SPECIAL_FIELDS)), "NORMAL_FIELDS trùng SPECIAL_FIELDS"

CSV_FIELDS = COMMON_FIELDS + NORMAL_FIELDS + SPECIAL_FIELDS

# Từ khoá minh chứng cần nộp cho dạng special (thêm vào đây nếu có loại mới)
REQUIRED_DOC_KEYWORDS = ("THPT", "HSA", "SAT", "IELTS/TOEFL", "Giấy chứng nhận đoạt giải", "Học bạ đủ 6 kỳ")

RecordType = Literal["normal", "special"]
RowData = dict[str, int | float | str | bool]

# Cache khoá chính đã lưu để tránh đọc lại toàn bộ CSV mỗi lần ghi
_SEEN_KEYS: dict[Path, set[str]] = {}


# ---------------------------------------------------------------------------
# 1. Helper dùng chung (đọc bảng HTML, ép kiểu số, ghi CSV)
# ---------------------------------------------------------------------------

def _parse_float(raw: str) -> float | str:
    raw = raw.strip()
    if not raw:
        return ""
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return ""


def _parse_table_rows(soup: BeautifulSoup) -> dict[str, str]:
    """Đọc mọi cặp (nhãn: giá trị) từ các thẻ <tr> trong bảng HTML."""
    data: dict[str, str] = {}
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        label = tds[0].get_text(strip=True).rstrip(":").strip()
        if not label:
            continue
        container = tds[1].find("strong") or tds[1]
        sep = "\n" if label == "Ghi chú" else " "
        data[label] = container.get_text(sep, strip=True)
    return data


def _load_seen_keys(csv_path: Path, fieldnames: tuple[str, ...]) -> set[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, lineterminator="\n").writerow(fieldnames)
        return set()

    with csv_path.open("rb") as f:
        has_bom = f.read(3) == b"\xef\xbb\xbf"

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        existing_header = tuple(reader.fieldnames or ())
        existing_rows = list(reader)

    if existing_header != fieldnames:
        removed_cols = [c for c in existing_header if c not in fieldnames]
        if removed_cols:
            raise ValueError(
                f"Header của {csv_path} có cột không nằm trong fieldnames: {removed_cols}"
            )
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", lineterminator="\n")
            writer.writeheader()
            writer.writerows(existing_rows)
    elif not has_bom:
        csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())

    pk = fieldnames[0]
    return {str(r.get(pk, "")).strip() for r in existing_rows if str(r.get(pk, "")).strip()}


def save_csv_row(csv_path: Path, fieldnames: tuple[str, ...], row: RowData) -> bool:
    """Ghi 1 dòng vào CSV nếu khoá chính (cột đầu tiên) chưa tồn tại."""
    key_path = csv_path.resolve()
    if key_path not in _SEEN_KEYS:
        _SEEN_KEYS[key_path] = _load_seen_keys(csv_path, fieldnames)

    pk_val = str(row.get(fieldnames[0], "")).strip()
    if not pk_val or pk_val in _SEEN_KEYS[key_path]:
        return False

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n").writerow(row)
    _SEEN_KEYS[key_path].add(pk_val)
    return True


# ---------------------------------------------------------------------------
# 2. Dạng NORMAL (thí sinh đăng ký nguyện vọng) -> COMMON_FIELDS + NORMAL_FIELDS
# ---------------------------------------------------------------------------

def _parse_dknv(note_text: str) -> bool | str:
    lower_note = note_text.lower()
    if re.search(r"không\s+đknv", lower_note):
        return False
    if "đknv" in lower_note:
        return True
    return ""


def _extract_normal_fields(raw: dict[str, str]) -> tuple[RowData, bool]:
    if "Kết quả" in raw:
        raise ValueError("Dữ liệu có nhãn 'Kết quả', không phải dạng 'normal'.")

    note_text = raw.get("Ghi chú", "")
    result: RowData = {
        "Số CCCD": raw.get("Số CCCD", ""),
        "Họ và tên": raw.get("Họ và tên", ""),
        "Ngày sinh": raw.get("Ngày sinh", ""),
        "ĐKNV xét tuyển": _parse_dknv(note_text),
    }
    has_bonus = False

    # Duyệt từng dòng riêng để regex mục này không bắt nhầm "Quy đổi" của mục khác
    for line in note_text.splitlines():
        line = line.strip()
        if not line or not re.search(r"\w", line):
            continue
        if re.match(r"^THPT\s*:", line, flags=re.IGNORECASE):
            continue

        matched = False

        if m := re.search(r"Điểm\s*xét\s*MAX\s*:\s*([\d.,]+)", line, flags=re.IGNORECASE):
            result["Điểm xét TN MAX"] = _parse_float(m.group(1))
            matched = True

        if m := re.search(r"Tổ\s*hợp\s*:\s*([^\s;,(]+)", line, flags=re.IGNORECASE):
            result["Tổ hợp xét TN"] = m.group(1).strip()
            matched = True

        if m := re.search(
            r"HSA(?:\s*\d{4})?\s*:\s*(\d+)(?:.*?Quy\s*đổi\s*:\s*([\d.,]+)(?:\s*\(([^\s+\-][^)]*)\))?)?",
            line,
            flags=re.IGNORECASE,
        ):
            result["HSA 2026"] = int(m.group(1))
            if m.group(2):
                result["Quy đổi HSA"] = _parse_float(m.group(2))
            if m.group(3):
                result["Tổ hợp xét HSA"] = m.group(3).strip()
            matched = True

        if m := re.search(
            r"SAT\s*:\s*(\d+)(?:.*?Quy\s*đổi\s*:\s*([\d.,]+))?",
            line,
            flags=re.IGNORECASE,
        ):
            result["SAT"] = int(m.group(1))
            if m.group(2):
                result["Quy đổi SAT"] = _parse_float(m.group(2))
            matched = True

        if m := re.search(
            r"IELTS\s*:\s*([\d.,]+)(?:.*?Quy\s*đổi\s*:\s*([\d.,]+))?",
            line,
            flags=re.IGNORECASE,
        ):
            result["IELTS"] = _parse_float(m.group(1))
            if m.group(2):
                result["Quy đổi IELTS"] = _parse_float(m.group(2))
            matched = True

        if m := re.search(r"ƯTXT\s*:\s*(.*)", line, flags=re.IGNORECASE):
            detail = re.sub(r"\(\s*[+-]\s*[\d.,]+\s*\)\s*", "", m.group(1)).strip()
            if detail:
                result["ƯTXT"] = f"{result['ƯTXT']}; {detail}" if result.get("ƯTXT") else detail
            matched = True

        if re.search(r"đknv", line, flags=re.IGNORECASE):
            matched = True

        if not matched:
            has_bonus = True

    return result, has_bonus


# ---------------------------------------------------------------------------
# 3. Dạng SPECIAL (thí sinh có kết quả xét tuyển) -> COMMON_FIELDS + SPECIAL_FIELDS
# ---------------------------------------------------------------------------

def _parse_required_docs(note_text: str) -> tuple[str, bool]:
    """Tách các loại minh chứng cần nộp trong Ghi chú dạng special.

    - Khớp từ khoá trong REQUIRED_DOC_KEYWORDS (hỗ trợ dạng 'A/B' khớp A hoặc B).
    - Nếu có dòng minh chứng không khớp từ khoá nào -> thêm 'bonus' và trả has_bonus=True.
    - Nếu không có mục minh chứng nào -> trả về ('false', False).
    """
    doc_lines: list[str] = []
    in_docs_section = False

    for raw_line in note_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        is_bullet = bool(re.match(r"^[-*•]", line))
        if not is_bullet and re.search(r"minh\s+chứng", line, flags=re.IGNORECASE):
            in_docs_section = True
            # Trường hợp có nội dung ngay sau dấu ':' trên cùng dòng tiêu đề
            if ":" in line:
                tail = line.split(":", 1)[1].strip()
                if tail:
                    doc_lines.append(tail)
            continue

        if in_docs_section:
            # Gặp mục '+' mới (ví dụ '+ Lưu ý: ...') thì kết thúc phần minh chứng
            if line.startswith("+"):
                break
            cleaned = re.sub(r"^[-*•]+\s*", "", line).strip()
            if cleaned:
                doc_lines.append(cleaned)
        elif is_bullet and not re.search(r"mã\s+sinh\s+viên", line, flags=re.IGNORECASE):
            cleaned = re.sub(r"^[-*•]+\s*", "", line).strip()
            if cleaned:
                doc_lines.append(cleaned)

    if not doc_lines:
        return "false", False

    matched_set: set[str] = set()
    has_bonus = False

    for doc_line in doc_lines:
        line_matched = False
        for kw in REQUIRED_DOC_KEYWORDS:
            # 'IELTS/TOEFL' -> regex r'\b(?:IELTS|TOEFL)\b'
            alt = "|".join(re.escape(part) for part in kw.split("/"))
            if re.search(rf"\b(?:{alt})\b", doc_line, flags=re.IGNORECASE):
                line_matched = True
                matched_set.add(kw)
        if not line_matched:
            has_bonus = True

    result = [kw for kw in REQUIRED_DOC_KEYWORDS if kw in matched_set]
    if has_bonus:
        result.append("bonus")

    return (", ".join(result) if result else "false"), has_bonus


def _extract_special_fields(raw: dict[str, str]) -> tuple[RowData, bool]:
    if "Kết quả" not in raw:
        raise ValueError("Dữ liệu thiếu nhãn 'Kết quả', không phải dạng 'special'.")

    note_text = raw.get("Ghi chú", "")
    required_docs, has_bonus = _parse_required_docs(note_text)
    return {
        "Số CCCD": raw.get("Số CCCD", ""),
        "Họ và tên": raw.get("Họ và tên", ""),
        "Ngày sinh": raw.get("Ngày sinh", ""),
        "Điểm xét": _parse_float(raw.get("Điểm xét", "")),
        "Kết quả": raw.get("Kết quả", ""),
        "NV trúng tuyển": raw.get("Nguyện vọng trúng tuyển", ""),
        "MC cần nộp": required_docs,
    }, has_bonus


# ---------------------------------------------------------------------------
# 4. Điểm vào duy nhất (bắt buộc chỉ rõ record_type: "normal" | "special")
# ---------------------------------------------------------------------------

def save_extracted_info(
    soup: BeautifulSoup,
    record_type: RecordType,
    csv_path: Path = EXTRACTED_CSV,
) -> tuple[bool, bool]:
    """Trích xuất theo đúng nhánh 'normal' hoặc 'special' và lưu vào CSV.

    Trả về (saved, has_bonus):
    - Nhánh 'normal': has_bonus=True khi gặp dòng lạ không khớp các phương thức đã biết.
    - Nhánh 'special': has_bonus=True khi có dòng minh chứng không khớp REQUIRED_DOC_KEYWORDS.
    """
    raw = _parse_table_rows(soup)
    if not raw.get("Số CCCD"):
        return False, False

    has_bonus = False
    if record_type == "normal":
        allowed_fields = set(COMMON_FIELDS + NORMAL_FIELDS)
        parsed, has_bonus = _extract_normal_fields(raw)
    elif record_type == "special":
        allowed_fields = set(COMMON_FIELDS + SPECIAL_FIELDS)
        parsed, has_bonus = _extract_special_fields(raw)
    else:
        raise ValueError(f"record_type không hợp lệ: {record_type!r}")

    invalid_cols = set(parsed) - allowed_fields
    if invalid_cols:
        raise ValueError(
            f"Nhánh '{record_type}' ghi nhầm cột không được phép: {sorted(invalid_cols)}"
        )

    row: RowData = {field: "" for field in CSV_FIELDS}
    row.update(parsed)
    saved = save_csv_row(csv_path, CSV_FIELDS, row)
    return saved, has_bonus
