import argparse
import hashlib
import os
import random
import re
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
HASH16_RE = re.compile(r"^[0-9a-f]{16}$")


def file_sha256(path: Path) -> str:
    """Tính SHA-256 hash theo nội dung byte của file ảnh."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash16_for_entry(stem: str, path: str | Path) -> tuple[str, bool]:
    """Lấy 16 ký tự cuối của SHA-256: ưu tiên đọc từ tên file, fallback đọc nội dung.

    Trả về (hash16, used_fallback).
    """
    stem_lower = stem.lower()
    if HASH16_RE.fullmatch(stem_lower):
        return stem_lower, False
    return file_sha256(Path(path))[-16:], True


def collect_existing(dst_dir: Path) -> tuple[set[str], dict[str, dict[str, int]], int]:
    """Thu thập hash16 và số lượng ảnh hiện có theo từng lớp và từng tập train/val/test."""
    existing_hashes: set[str] = set()
    existing_counts: dict[str, dict[str, int]] = {}
    fallback_count = 0

    for split_name in ("train", "val", "test"):
        split_dir = dst_dir / split_name
        if not split_dir.is_dir():
            continue
        with os.scandir(split_dir) as class_entries:
            for class_entry in class_entries:
                if not class_entry.is_dir():
                    continue
                label = class_entry.name
                counts = existing_counts.setdefault(label, {"train": 0, "val": 0, "test": 0})
                with os.scandir(class_entry.path) as file_entries:
                    for entry in file_entries:
                        if not entry.is_file():
                            continue
                        stem, ext = os.path.splitext(entry.name)
                        if ext.lower() not in IMAGE_EXTENSIONS:
                            continue
                        hash16, used_fallback = hash16_for_entry(stem, entry.path)
                        if used_fallback:
                            fallback_count += 1
                        existing_hashes.add(hash16)
                        counts[split_name] += 1

    return existing_hashes, existing_counts, fallback_count


def split_class_files(
    files: list[Path],
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Chia danh sách ảnh mới của 1 lớp thành train / val / test.

    Ưu tiên luôn có ít nhất 1 ảnh ở tập train khi lớp có ít dữ liệu mới.
    """
    n = len(files)
    if n == 0:
        return [], [], []
    if n == 1:
        return files, [], []
    if n == 2:
        return files[:1], files[1:2], []

    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio))

    if n_train + n_val >= n:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1

    train_files = files[:n_train]
    val_files = files[n_train : n_train + n_val]
    test_files = files[n_train + n_val :]
    return train_files, val_files, test_files


def copy_files(files: list[Path], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for src_file in files:
        dest = target_dir / src_file.name
        if dest.exists():
            # Đảm bảo không ghi đè nếu 2 ảnh khác nội dung nhưng trùng tên file
            stem, suffix = src_file.stem, src_file.suffix
            short_hash = file_sha256(src_file)[:8]
            dest = target_dir / f"{stem}_{short_hash}{suffix}"
        shutil.copy2(src_file, dest)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Chia thêm dữ liệu mới từ dataset_processed vào dataset_splited (giữ dữ liệu cũ, lọc trùng bằng SHA-256 16 ký tự cuối)."
    )
    parser.add_argument("--src", type=str, default=str(base_dir / "dataset_processed"), help="Thư mục nguồn")
    parser.add_argument("--dst", type=str, default=str(base_dir / "dataset_splited"), help="Thư mục đích")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Tỉ lệ tập train")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Tỉ lệ tập val")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Tỉ lệ tập test")
    parser.add_argument("--seed", type=int, default=42, help="Seed để chia ngẫu nhiên lặp lại được")
    args = parser.parse_args()

    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Tổng tỉ lệ train + val + test phải bằng 1.0 (hiện tại: {total_ratio:.4f})")

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {src_dir}")

    class_dirs = sorted(p for p in src_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"Không tìm thấy thư mục nhãn nào trong: {src_dir}")

    # Giữ nguyên dữ liệu đã có trong train/val/test
    for split_name in ("train", "val", "test"):
        (dst_dir / split_name).mkdir(parents=True, exist_ok=True)

    print(f"Nguồn : {src_dir}")
    print(f"Đích  : {dst_dir} (giữ nguyên dữ liệu cũ, lọc trùng bằng SHA-256 16 ký tự cuối)")
    print(f"Tỉ lệ : train={args.train_ratio:.0%}, val={args.val_ratio:.0%}, test={args.test_ratio:.0%} (seed={args.seed})\n")
    print("Đang quét dữ liệu có sẵn ở thư mục đích...", end=" ", flush=True)

    existing_hashes, existing_counts, existing_fallback = collect_existing(dst_dir)
    if existing_fallback:
        print(f"xong ({len(existing_hashes)} hash unique, đọc nội dung {existing_fallback} ảnh không theo tên hash16).\n", flush=True)
    else:
        print(f"xong ({len(existing_hashes)} hash unique).\n", flush=True)

    num_keys = (
        "existing", "new", "dup",
        "add_train", "add_val", "add_test",
        "tot_train", "tot_val", "tot_test", "tot_all",
    )
    col_headers = ("Có sẵn", "Mới", "Trùng", "Train", "Val", "Test", "Train", "Val", "Test", "Tổng")
    label_w = max(len("Lớp"), len("TỔNG"), *(len(p.name) for p in class_dirs))
    col_w = 6  # vừa nhãn cột và số đến 999,999

    def span(n_cols: int) -> int:
        return n_cols * (col_w + 2) + (n_cols - 1)

    group_border = (
        f"+-{'-' * label_w}-+"
        f"{'-' * span(3)}+"
        f"{'-' * span(3)}+"
        f"{'-' * span(4)}+"
    )
    col_border = f"+-{'-' * label_w}-+" + "+".join("-" * (col_w + 2) for _ in num_keys) + "+"

    def format_row(row: dict[str, int | str]) -> str:
        cells = "|".join(f" {row[k]:>{col_w}} " for k in num_keys)
        return f"| {row['label']:<{label_w}} |{cells}|"

    print(group_border)
    print(
        f"| {'':<{label_w}} |"
        f"{'Trước & lọc trùng':^{span(3)}}|"
        f"{'Thêm mới đợt này':^{span(3)}}|"
        f"{'Tổng sau khi cập nhật':^{span(4)}}|"
    )
    print(col_border)
    header_cells = "|".join(f" {h:>{col_w}} " for h in col_headers)
    print(f"| {'Lớp':<{label_w}} |{header_cells}|")
    print(col_border, flush=True)

    rng = random.Random(args.seed)
    totals: dict[str, int | str] = {"label": "TỔNG", **{k: 0 for k in num_keys}}
    duplicates: list[str] = []

    for class_dir in class_dirs:
        label = class_dir.name
        with os.scandir(class_dir) as entries:
            file_items = sorted(
                (entry.name, entry.path)
                for entry in entries
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
            )

        new_files: list[Path] = []
        dup_count = 0

        for name, path_str in file_items:
            stem = os.path.splitext(name)[0]
            digest, _ = hash16_for_entry(stem, path_str)
            if digest in existing_hashes:
                dup_count += 1
                duplicates.append(f"{label}/{name} (hash16={digest})")
                continue
            existing_hashes.add(digest)
            new_files.append(Path(path_str))

        rng.shuffle(new_files)
        train_files, val_files, test_files = split_class_files(
            new_files, args.train_ratio, args.val_ratio
        )

        if train_files:
            copy_files(train_files, dst_dir / "train" / label)
        if val_files:
            copy_files(val_files, dst_dir / "val" / label)
        if test_files:
            copy_files(test_files, dst_dir / "test" / label)

        old = existing_counts.get(label, {"train": 0, "val": 0, "test": 0})
        old_total = old["train"] + old["val"] + old["test"]
        after_train = old["train"] + len(train_files)
        after_val = old["val"] + len(val_files)
        after_test = old["test"] + len(test_files)

        row: dict[str, int | str] = {
            "label": label,
            "existing": old_total,
            "new": len(new_files),
            "dup": dup_count,
            "add_train": len(train_files),
            "add_val": len(val_files),
            "add_test": len(test_files),
            "tot_train": after_train,
            "tot_val": after_val,
            "tot_test": after_test,
            "tot_all": after_train + after_val + after_test,
        }
        for k in num_keys:
            totals[k] = int(totals[k]) + int(row[k])

        print(format_row(row), flush=True)

    print(col_border)
    print(format_row(totals))
    print(col_border, flush=True)

    grand_total = int(totals["tot_all"])
    print("\nTóm tắt dataset sau khi cập nhật:")
    if grand_total > 0:
        for name, tot_key, add_key in (
            ("Train", "tot_train", "add_train"),
            ("Val", "tot_val", "add_val"),
            ("Test", "tot_test", "add_test"),
        ):
            val = int(totals[tot_key])
            add_val = int(totals[add_key])
            pct = val / grand_total * 100
            print(f"  {name:<5}: {val:>{col_w}} ảnh ({pct:5.1f}%)  [+{add_val} mới]")
    print(
        f"  {'Tổng':<5}: {grand_total:>{col_w}} ảnh          "
        f"[+{totals['new']} mới | bỏ qua {totals['dup']} ảnh trùng]"
    )

    if duplicates:
        print(f"\n[Trùng hash] Đã bỏ qua {len(duplicates)} ảnh (không lưu lại):")
        for item in duplicates[:15]:
            print(f"  - {item}")
        if len(duplicates) > 15:
            print(f"  ... và {len(duplicates) - 15} ảnh khác.")


if __name__ == "__main__":
    main()
