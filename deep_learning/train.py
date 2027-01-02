import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from .architectures import MODELS, build_model
except ImportError:
    from architectures import MODELS, build_model

BASE_DIR = Path(__file__).resolve().parent


class FixedClassImageFolder(datasets.ImageFolder):
    """Giữ cố định mapping nhãn theo tập train dù val/test có thể thiếu lớp khi ít dữ liệu."""

    def __init__(self, root: Path, transform=None, class_to_idx: dict[str, int] | None = None):
        self._fixed_class_to_idx = class_to_idx
        super().__init__(root=str(root), transform=transform, allow_empty=True)

    def find_classes(self, directory: str):
        if self._fixed_class_to_idx is None:
            return super().find_classes(directory)
        classes = list(self._fixed_class_to_idx.keys())
        return classes, dict(self._fixed_class_to_idx)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def make_loader(dataset, batch_size: int, shuffle: bool) -> DataLoader | None:
    if dataset is None or len(dataset) == 0:
        return None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train model trên dataset_splited (CPU hoặc GPU).")
    parser.add_argument("--data-dir", type=str, default=str(BASE_DIR / "dataset_splited"), help="Thư mục chứa train/val/test")
    parser.add_argument(
        "--model",
        type=str,
        default="simplecnn",
        choices=list(MODELS.keys()),
        help="Tên kiến trúc model đã đăng ký trong architectures.py",
    )
    parser.add_argument(
        "--epochs",
        required=True,
        type=int,
        default=20,
        help="Số epoch huấn luyện"
    )
    parser.add_argument(
        "--batch-size",
        required=True,
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--save-path",
        required=True,
        type=str,
        default=str(BASE_DIR / "models" / "cnn_model.pt"),
        help="Đường dẫn file lưu checkpoint tốt nhất. Ví dụ: deep_learning/models/resse_model.pt",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=str(BASE_DIR / "training_history.csv"),
        help="Đường dẫn file lưu CSV lịch sử train/val theo epoch"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}. Hãy chạy split_dataset.py trước.")

    img_size = (30, 24)  # (height, width)
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_ds = FixedClassImageFolder(train_dir, transform=transform)
    classes = train_ds.classes
    class_to_idx = train_ds.class_to_idx

    val_ds = (
        FixedClassImageFolder(val_dir, transform=transform, class_to_idx=class_to_idx)
        if val_dir.is_dir() and any(val_dir.rglob("*.*"))
        else None
    )
    test_ds = (
        FixedClassImageFolder(test_dir, transform=transform, class_to_idx=class_to_idx)
        if test_dir.is_dir() and any(test_dir.rglob("*.*"))
        else None
    )

    print(f"Classes ({len(classes)}): {classes}")
    print(
        f"Samples -> train: {len(train_ds)}, "
        f"val: {len(val_ds) if val_ds else 0}, "
        f"test: {len(test_ds) if test_ds else 0}\n"
    )

    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False)
    test_loader = make_loader(test_ds, args.batch_size, shuffle=False)

    print(f"Using model: {args.model}")
    model = build_model(args.model, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_score = -1.0
    best_val_loss = float("inf")
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.history_path)
    history: list[dict[str, float | int | str]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        row: dict[str, float | int | str] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": "",
            "val_acc": "",
        }

        msg = f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%}"

        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            row["val_loss"] = val_loss
            row["val_acc"] = val_acc
            msg += f" | Val Loss: {val_loss:.4f}, Acc: {val_acc:.2%}"

            # Chọn checkpoint tốt nhất CHỈ dựa trên tập val (không dùng tập test)
            is_better = (val_acc > best_score) or (val_acc == best_score and val_loss < best_val_loss)
            if is_better:
                best_score = val_acc
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_name": args.model,
                        "model_state": model.state_dict(),
                        "classes": classes,
                        "img_size": img_size,
                    },
                    save_path,
                )
        else:
            torch.save(
                {
                    "model_name": args.model,
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "img_size": img_size,
                },
                save_path,
            )

        history.append(row)
        print(msg)

    fieldnames = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    print(f"\nĐã lưu checkpoint tốt nhất tại: {save_path}")
    print(f"Đã lưu lịch sử huấn luyện tại: {history_path}")

    if test_loader is not None:
        ckpt = torch.load(save_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"Kết quả trên tập Test -> Loss: {test_loss:.4f}, Acc: {test_acc:.2%} ({len(test_ds)} ảnh)")


if __name__ == "__main__":
    main()
