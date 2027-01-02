import argparse
import hashlib
import io
import shutil
import uuid
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

try:
    from .predict import DEFAULT_MODEL_PATH, crop_image, load_model
except ImportError:
    from predict import DEFAULT_MODEL_PATH, crop_image, load_model

# ================== CẤU HÌNH MẶC ĐỊNH ==================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SRC_DIR = BASE_DIR / "dataset"               # Thư mục chứa ảnh captcha gốc mới tải về
DEFAULT_DST_DIR = BASE_DIR / "dataset_processed"     # Thư mục pool đầu ra (chia theo nhãn 0..9)
DEFAULT_ARCHIVED_DIR = DEFAULT_SRC_DIR / "archived"  # Nơi lưu trữ ảnh gốc sau khi gán nhãn xong
DEFAULT_REVIEW_DIR = DEFAULT_SRC_DIR / "review"      # Nơi tách ảnh tự tin thấp (khi bật --move-low-conf)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# =======================================================


def get_raw_images(src_dir: Path) -> list[Path]:
    """Chỉ quét các file ảnh nằm trực tiếp trong src_dir (bỏ qua thư mục con như archived/review)."""
    if not src_dir.is_dir():
        return []
    return sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def move_file_safe(src_path: Path, dst_dir: Path) -> Path:
    """Di chuyển file sang dst_dir; nếu trùng tên thì gắn thêm hậu tố ngẫu nhiên để không ghi đè."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dst_dir / src_path.name
    if dest_path.exists():
        dest_path = dst_dir / f"{src_path.stem}_{uuid.uuid4().hex[:6]}{src_path.suffix}"
    shutil.move(str(src_path), str(dest_path))
    return dest_path


def crop_to_bytes_and_hash(crop: Image.Image) -> tuple[bytes, str]:
    """Xuất ảnh cắt ra bytes PNG và lấy 16 ký tự cuối của SHA-256 trên đúng bytes đó."""
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    hash16 = hashlib.sha256(raw_bytes).hexdigest()[-16:]
    return raw_bytes, hash16


def prepare_transform(transform):
    """Nếu bước đầu là Grayscale(1) thì chuyển thẳng ảnh sang mode 'L' để tránh đổi RGB trung gian."""
    if (
        isinstance(transform, transforms.Compose)
        and transform.transforms
        and isinstance(transform.transforms[0], transforms.Grayscale)
        and transform.transforms[0].num_output_channels == 1
    ):
        return transforms.Compose(transform.transforms[1:]), "L"
    return transform, "RGB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tự động cắt 5 phần ảnh từ dataset/, dự đoán nhãn bằng model đã train, "
            "lưu vào dataset_processed/<nhãn>/<sha256[-16:]>.png và lưu trữ ảnh gốc."
        )
    )
    parser.add_argument(
        "--src-dir",
        type=str,
        default=str(DEFAULT_SRC_DIR),
        help="Thư mục nguồn chứa ảnh gốc chưa gán nhãn (mặc định: deep_learning/dataset).",
    )
    parser.add_argument(
        "--dst-dir",
        type=str,
        default=str(DEFAULT_DST_DIR),
        help="Thư mục đích lưu ảnh đã cắt theo nhãn (mặc định: deep_learning/dataset_processed).",
    )
    parser.add_argument(
        "--archived-dir",
        type=str,
        default=str(DEFAULT_ARCHIVED_DIR),
        help="Thư mục lưu trữ ảnh gốc sau khi gán nhãn thành công (mặc định: dataset/archived).",
    )
    parser.add_argument(
        "--review-dir",
        type=str,
        default=str(DEFAULT_REVIEW_DIR),
        help="Thư mục chứa ảnh có độ tự tin thấp khi bật --move-low-conf (mặc định: dataset/review).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Đường dẫn checkpoint model .pt (mặc định: deep_learning/models/resse_model.pt).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Tên kiến trúc trong architectures.py. Để trống (None) sẽ tự đọc từ khóa 'model_name' trong file .pt.",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.95,
        help=(
            "Ngưỡng độ tự tin tối thiểu (0.0 -> 1.0) áp dụng cho TỪNG chữ số trong 5 phần cắt. "
            "Chỉ cần 1 chữ số thấp hơn ngưỡng này thì cả ảnh gốc sẽ bị giữ lại để gán tay (mặc định: 0.95)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help=(
            "Số ảnh captcha GỐC xử lý trong 1 batch suy luận. "
            "Vì mỗi ảnh cắt thành 5 phần, model sẽ nhận batch_size * 5 tensor mỗi lượt (mặc định: 64)."
        ),
    )
    parser.add_argument(
        "--move-low-conf",
        action="store_true",
        help="Di chuyển ảnh tự tin thấp sang --review-dir thay vì để nguyên trong --src-dir.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Không di chuyển ảnh gốc vào --archived-dir sau khi lưu xong 5 ảnh cắt.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử để xem thống kê dự đoán, KHÔNG ghi file mới và KHÔNG di chuyển ảnh gốc.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.min_conf <= 1.0):
        raise ValueError(f"--min-conf phải nằm trong [0.0, 1.0], hiện tại: {args.min_conf}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size phải >= 1, hiện tại: {args.batch_size}")

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    archived_dir = Path(args.archived_dir)
    review_dir = Path(args.review_dir)

    raw_images = get_raw_images(src_dir)
    if not raw_images:
        print(f"Không có ảnh nào trong: {src_dir}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, raw_transform = load_model(args.model, device, model_name=args.arch)
    eval_transform, img_mode = prepare_transform(raw_transform)

    print(f"Device    : {device}")
    print(f"Model     : {args.model}")
    print(f"Nguồn     : {src_dir} ({len(raw_images)} ảnh gốc)")
    print(f"Đích      : {dst_dir}")
    print(f"Min conf  : {args.min_conf:.2%} | Batch size: {args.batch_size} ảnh gốc")
    if args.dry_run:
        print("Chế độ    : DRY-RUN (không ghi file, không di chuyển ảnh)")
    print()

    accepted = 0
    low_conf = 0
    read_errors = 0
    crops_saved = 0
    crops_dup = 0
    per_class: Counter[str] = Counter()
    low_conf_samples: list[tuple[str, str, float]] = []

    for start in range(0, len(raw_images), args.batch_size):
        chunk = raw_images[start : start + args.batch_size]
        valid_items: list[tuple[Path, list[Image.Image]]] = []
        tensors: list[torch.Tensor] = []

        for img_path in chunk:
            try:
                crops = crop_image(img_path)
            except Exception as exc:
                read_errors += 1
                print(f"[Lỗi đọc ảnh] {img_path.name}: {exc}")
                continue
            valid_items.append((img_path, crops))
            for crop in crops:
                tensors.append(eval_transform(crop.convert(img_mode)))

        if not valid_items:
            continue

        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1)
            confs, pred_idxs = probs.max(dim=1)

        offset = 0
        for img_path, crops in valid_items:
            n_parts = len(crops)
            part_confs = [c.item() for c in confs[offset : offset + n_parts]]
            part_labels = [classes[idx.item()] for idx in pred_idxs[offset : offset + n_parts]]
            offset += n_parts

            min_part_conf = min(part_confs)
            if min_part_conf < args.min_conf:
                low_conf += 1
                low_conf_samples.append((img_path.name, "".join(part_labels), min_part_conf))
                if args.move_low_conf and not args.dry_run:
                    move_file_safe(img_path, review_dir)
                continue

            accepted += 1
            for crop, label in zip(crops, part_labels):
                per_class[label] += 1
                if args.dry_run:
                    crops_saved += 1
                    continue

                raw_bytes, hash16 = crop_to_bytes_and_hash(crop)
                label_dir = dst_dir / label
                label_dir.mkdir(parents=True, exist_ok=True)
                out_path = label_dir / f"{hash16}.png"
                if out_path.exists():
                    crops_dup += 1
                else:
                    out_path.write_bytes(raw_bytes)
                    crops_saved += 1

            if not args.dry_run and not args.no_archive:
                move_file_safe(img_path, archived_dir)

    print("=== TÓM TẮT AUTO-LABELING ===")
    print(f"  Ảnh gốc quét được : {len(raw_images)}")
    print(f"  Đạt ngưỡng tự động: {accepted}")
    print(f"  Tự tin thấp       : {low_conf}" + (f" (đã chuyển sang {review_dir})" if args.move_low_conf and not args.dry_run else " (giữ nguyên để gán tay)"))
    print(f"  Lỗi đọc ảnh       : {read_errors}")
    if args.dry_run:
        print(f"  Ảnh cắt dự kiến   : {crops_saved}")
    else:
        print(f"  Ảnh cắt đã lưu    : {crops_saved} (bỏ qua {crops_dup} ảnh trùng hash)")

    if per_class:
        dist = ", ".join(f"{lbl}:{per_class[lbl]}" for lbl in sorted(per_class))
        print(f"  Phân bố nhãn mới  : {dist}")

    if low_conf_samples:
        low_conf_samples.sort(key=lambda x: x[2])
        print(f"\nMột vài ảnh tự tin thấp (hiển thị tối đa 15/{len(low_conf_samples)}):")
        for name, pred_str, min_c in low_conf_samples[:15]:
            print(f"  - {name} | dự đoán={pred_str} | min_conf={min_c:.2%}")


if __name__ == "__main__":
    main()
