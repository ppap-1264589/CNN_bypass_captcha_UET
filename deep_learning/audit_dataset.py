import argparse
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from .predict import load_model
except ImportError:
    from predict import load_model

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


class AuditDataset(Dataset):
    def __init__(self, items: list[tuple[str, str, str]], transform, use_grayscale: bool):
        self.items = items
        self.transform = transform
        self.mode = "L" if use_grayscale else "RGB"

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path = self.items[idx][0]
        with Image.open(path) as img:
            if img.mode != self.mode:
                img = img.convert(self.mode)
            tensor = self.transform(img)
        return tensor, idx


def scan_dataset_items(data_dir: Path) -> list[tuple[str, str, str]]:
    """Quét nhanh ảnh bằng os.scandir(), trả về list (path, label, filename)."""
    items: list[tuple[str, str, str]] = []
    with os.scandir(data_dir) as class_entries:
        class_dirs = sorted(
            (e.name, e.path) for e in class_entries if e.is_dir()
        )
    for label, class_path in class_dirs:
        with os.scandir(class_path) as file_entries:
            file_items = sorted(
                (e.name, e.path)
                for e in file_entries
                if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTENSIONS
            )
        for filename, file_path in file_items:
            items.append((file_path, label, filename))
    return items


def find_split_by_name(split_root: str, split_root_exists: bool, label: str, filename: str) -> str:
    """Tra trực tiếp split theo tên file hash (O(1), không tính lại SHA-256)."""
    if not split_root_exists:
        return "?"
    for split_name in SPLITS:
        if os.path.isfile(os.path.join(split_root, split_name, label, filename)):
            return split_name
    return "not-found"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit dataset_processed bằng model đã train để tìm ảnh nghi ngờ gán nhãn nhầm."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(BASE_DIR / "dataset_processed"),
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="Đường dẫn đến file model (.pt) dùng cho việc audit dataset. Ví dụ: deep_learning/models/cnn_model.pt",
    )
    parser.add_argument("--split-dir", type=str, default=str(BASE_DIR / "dataset_splited"))
    parser.add_argument(
        "--check-split",
        action="store_true",
        help="Đối chiếu nhanh ảnh nghi ngờ thuộc train/val/test theo tên file hash",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size suy luận (mặc định: 512 trên GPU, 128 trên CPU)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Số worker DataLoader (mặc định: 0, thường tối ưu nhất trên Windows với ảnh nhỏ)",
    )
    parser.add_argument("--low-conf", type=float, default=0.80, help="Ngưỡng độ tự tin thấp để cảnh báo thêm")
    parser.add_argument("--arch", type=str, default=None)
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    batch_size = args.batch_size if args.batch_size is not None else (512 if use_cuda else 128)

    model, classes, transform = load_model(args.model, device, model_name=args.arch)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Nếu bước đầu trong transform là Grayscale(1), đọc thẳng mode "L" để tránh convert RGB thừa
    use_grayscale = False
    eval_transform = transform
    if (
        isinstance(transform, transforms.Compose)
        and transform.transforms
        and isinstance(transform.transforms[0], transforms.Grayscale)
        and transform.transforms[0].num_output_channels == 1
    ):
        use_grayscale = True
        eval_transform = transforms.Compose(transform.transforms[1:])

    device_desc = f"{device} ({torch.cuda.get_device_name(device)})" if use_cuda else str(device)
    print(f"Device    : {device_desc}", flush=True)
    print(f"Model     : {args.model}", flush=True)
    print(f"Batch size: {batch_size} | Workers: {args.num_workers}", flush=True)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {data_dir}")

    items = scan_dataset_items(data_dir)
    print(f"Tổng số ảnh kiểm tra: {len(items)}", flush=True)
    if not items:
        return

    unknown_labels = sorted({label for _, label, _ in items if label not in class_to_idx})
    if unknown_labels:
        print(f"[Cảnh báo] Nhãn không có trong model: {', '.join(unknown_labels)}", flush=True)

    ds = AuditDataset(items, eval_transform, use_grayscale=use_grayscale)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
    )

    mismatches = []
    low_conf_correct = []
    low_conf_threshold = args.low_conf

    with torch.inference_mode():
        for tensors, batch_idxs in loader:
            if use_cuda:
                tensors = tensors.to(device, non_blocking=True)
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1)
            confs, pred_idxs = probs.max(dim=1)

            # Chuyển kết quả cả batch về CPU một lần để tránh sync GPU->CPU trên từng ảnh
            confs_cpu = confs.cpu().tolist()
            pred_idxs_cpu = pred_idxs.cpu().tolist()
            idxs_cpu = batch_idxs.tolist()

            batch_mismatches = []
            for i, idx in enumerate(idxs_cpu):
                _, true_label, filename = items[idx]
                pred_label = classes[pred_idxs_cpu[i]]
                pred_conf = confs_cpu[i]

                if pred_label != true_label:
                    true_idx = class_to_idx.get(true_label)
                    batch_mismatches.append((i, pred_conf, true_idx, true_label, pred_label, filename))
                elif pred_conf < low_conf_threshold:
                    low_conf_correct.append((pred_conf, f"{true_label}/{filename}", true_label, filename))

            if batch_mismatches:
                row_indices = [m[0] for m in batch_mismatches]
                mismatch_probs = probs[row_indices].cpu().tolist()
                for (_, pred_conf, true_idx, true_label, pred_label, filename), row_probs in zip(
                    batch_mismatches, mismatch_probs
                ):
                    true_prob = row_probs[true_idx] if true_idx is not None else 0.0
                    mismatches.append((pred_conf, true_prob, f"{true_label}/{filename}", true_label, pred_label, filename))

    mismatches.sort(key=lambda x: (-x[0], x[1]))
    low_conf_correct.sort(key=lambda x: x[0])

    split_dir = args.split_dir
    split_dir_exists = os.path.isdir(split_dir) if args.check_split else False

    print(f"\n=== NGHI NGỜ GÁN NHÃN NHẦM (pred != label): {len(mismatches)} ảnh ===")
    for pred_conf, true_prob, rel_name, true_label, pred_label, filename in mismatches:
        suffix = (
            f" | split={find_split_by_name(split_dir, split_dir_exists, true_label, filename)}"
            if args.check_split
            else ""
        )
        print(
            f"  {rel_name:<25} | nhãn={true_label} -> model đoán={pred_label} "
            f"(conf={pred_conf:.2%}, prob_nhãn_gốc={true_prob:.2%}){suffix}"
        )

    print(f"\n=== ĐOÁN ĐÚNG NHƯNG TỰ TIN THẤP (conf < {low_conf_threshold:.0%}): {len(low_conf_correct)} ảnh ===")
    for pred_conf, rel_name, true_label, filename in low_conf_correct:
        suffix = (
            f" | split={find_split_by_name(split_dir, split_dir_exists, true_label, filename)}"
            if args.check_split
            else ""
        )
        print(f"  {rel_name:<25} | nhãn={true_label} (conf={pred_conf:.2%}){suffix}")


if __name__ == "__main__":
    main()
