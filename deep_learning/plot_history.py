import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_history(csv_path: Path) -> dict[str, list[float]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file lịch sử: {csv_path}. Hãy chạy train.py trước."
        )

    columns: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "test_loss": [],
        "test_acc": [],
    }
    epochs_val: list[int] = []
    epochs_test: list[int] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["epoch"])
            columns["epoch"].append(ep)
            columns["train_loss"].append(float(row["train_loss"]))
            columns["train_acc"].append(float(row["train_acc"]))

            if row.get("val_loss", "") != "":
                epochs_val.append(ep)
                columns["val_loss"].append(float(row["val_loss"]))
                columns["val_acc"].append(float(row["val_acc"]))

            if row.get("test_loss", "") != "":
                epochs_test.append(ep)
                columns["test_loss"].append(float(row["test_loss"]))
                columns["test_acc"].append(float(row["test_acc"]))

    columns["epochs_val"] = epochs_val
    columns["epochs_test"] = epochs_test
    return columns


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ Loss và Accuracy theo epoch.")
    parser.add_argument("--history", type=str, default=str(base_dir / "training_history.csv"), help="File CSV lịch sử train")
    parser.add_argument("--out", type=str, default=str(base_dir / "plots" / "training_curves.png"), help="File ảnh biểu đồ xuất ra")
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ hiển thị biểu đồ")
    args = parser.parse_args()

    data = read_history(Path(args.history))
    epochs = data["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # --- Biểu đồ Loss ---
    ax_loss = axes[0]
    ax_loss.plot(epochs, data["train_loss"], label="Train", marker="o", markersize=3)
    if data["val_loss"]:
        ax_loss.plot(data["epochs_val"], data["val_loss"], label="Val", marker="s", markersize=3)
    if data["test_loss"]:
        ax_loss.plot(data["epochs_test"], data["test_loss"], label="Test (chỉ tham khảo)", linestyle="--", marker="^", markersize=3)
    ax_loss.set_title("Loss theo Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (CrossEntropy)")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    # --- Biểu đồ Accuracy ---
    ax_acc = axes[1]
    ax_acc.plot(epochs, [v * 100 for v in data["train_acc"]], label="Train", marker="o", markersize=3)
    if data["val_acc"]:
        ax_acc.plot(data["epochs_val"], [v * 100 for v in data["val_acc"]], label="Val", marker="s", markersize=3)
    if data["test_acc"]:
        ax_acc.plot(data["epochs_test"], [v * 100 for v in data["test_acc"]], label="Test (chỉ tham khảo)", linestyle="--", marker="^", markersize=3)
    ax_acc.set_title("Accuracy theo Epoch")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Đã lưu biểu đồ tại: {out_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
