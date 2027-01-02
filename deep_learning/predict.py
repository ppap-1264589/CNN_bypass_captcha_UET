import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

try:
    from .architectures import build_model
except ImportError:
    from architectures import build_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "resse_model.pt"
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DEVICE_LOGGED = False

# Khớp với cấu hình cắt ảnh trong label_preview.py
NUM_PARTS = 5
PART_W, PART_H = 24, 30
PART_OFFSETS_X = [8, 4, 0, -4, -8]  # Độ dịch ngang (px) cho phần 1..5 (dương: phải, âm: trái)


def crop_image(image_path: str | Path) -> list[Image.Image]:
    """Đọc ảnh và cắt thành 5 phần (24x30) theo đúng offset lúc gán nhãn."""
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        if img.size != (PART_W * NUM_PARTS, PART_H):
            img = img.resize((PART_W * NUM_PARTS, PART_H))
        else:
            img = img.copy()

    crops: list[Image.Image] = []
    for i in range(NUM_PARTS):
        offset = PART_OFFSETS_X[i] if i < len(PART_OFFSETS_X) else 0
        left = max(0, min(img.width - PART_W, i * PART_W + offset))
        right = left + PART_W
        crops.append(img.crop((left, 0, right, PART_H)))

    return crops


def load_model(model_path: str | Path, device: torch.device, model_name: str | None = None):
    """Tải checkpoint đã train (model_state, classes, img_size, model_name)."""
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    classes: list[str] = ckpt["classes"]
    img_size: tuple[int, int] = tuple(ckpt["img_size"])  # (height, width)
    arch_name: str = model_name or ckpt.get("model_name", "simplecnn")

    model = build_model(arch_name, num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return model, classes, transform


def predict_image(
    image_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: torch.device | None = None,
    model_name: str | None = None,
) -> tuple[str, list[tuple[str, float]]]:
    """Nhận đường dẫn ảnh captcha -> trả về (chuỗi số dự đoán, [(chữ số, độ tự tin), ...])."""
    global _DEVICE_LOGGED
    if device is None:
        device = DEFAULT_DEVICE

    if not _DEVICE_LOGGED:
        _DEVICE_LOGGED = True
        if device.type == "cuda":
            print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
        else:
            print(f"Using device: {device}")

    model, classes, transform = load_model(model_path, device, model_name=model_name)
    crops = crop_image(image_path)

    # Gom 5 ảnh đã cắt thành 1 batch shape (5, 1, 30, 24)
    batch = torch.stack([transform(crop) for crop in crops]).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        confs, pred_idxs = probs.max(dim=1)

    details = [(classes[idx.item()], conf.item()) for idx, conf in zip(pred_idxs, confs)]
    result = "".join(digit for digit, _ in details)
    return result, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Dự đoán dãy số từ ảnh captcha.")
    parser.add_argument("--image", type=str, default="preview.png", help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Đường dẫn checkpoint model")
    parser.add_argument("--arch", type=str, default=None, help="Tên kiến trúc (mặc định tự đọc từ checkpoint)")
    args = parser.parse_args()

    result, details = predict_image(args.image, args.model, model_name=args.arch)
    print(f"Ảnh: {args.image}")
    for i, (digit, conf) in enumerate(details, start=1):
        print(f"  Phần {i} (offset {PART_OFFSETS_X[i - 1]:+d}): {digit} ({conf:.2%})")
    print(f"Kết quả: {result}")


if __name__ == "__main__":
    main()
