import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 30x24 -> 15x12
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 15x12 -> 7x6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 6, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SimpleCNN2(nn.Module):
    """Kiến trúc nâng cấp nhẹ từ SimpleCNN: thêm BatchNorm, tầng Conv thứ 3 và Dropout."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 30x24 -> 15x12
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 15x12 -> 7x6
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 7x6 -> 3x3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * scale


class ResSEBlock(nn.Module):
    """Residual block kết hợp GroupNorm, SiLU và SE attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, reduction: int = 4, num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, out_ch)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.se = SEBlock(out_ch, reduction=reduction)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.se(self.norm2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class ResSECNN(nn.Module):
    """Kiến trúc Residual + SE Attention (~399k tham số) với Split-Vertical Pool (2x1 Avg + Max)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        # Stage 1: giữ full-res 30x24
        self.stage1 = ResSEBlock(32, 32, stride=1)
        # Stage 2: 30x24 -> 15x12
        self.stage2 = nn.Sequential(
            ResSEBlock(32, 64, stride=2),
            ResSEBlock(64, 64, stride=1),
        )
        # Stage 3: 15x12 -> 8x6 (không ép về 3x3 như SimpleCNN2)
        self.stage3 = ResSEBlock(64, 128, stride=2)

        # Split-Vertical Pool (nửa trên / nửa dưới) giữ thông tin phân biệt 6 vs 9, 2 vs 7
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((2, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 * 2 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        pooled = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1).flatten(1)
        return self.classifier(pooled)


# Đăng ký các kiến trúc model tại đây.
# Khi thêm kiến trúc mới, chỉ cần:
#   1. Định nghĩa class Model(nn.Module) với __init__(self, num_classes: int)
#   2. Thêm dòng "ten_model": Model vào dict MODELS bên dưới.
MODELS: dict[str, type[nn.Module]] = {
    "simplecnn": SimpleCNN,
    "simplecnn2": SimpleCNN2,
    "ressecnn": ResSECNN,
}


def build_model(model_name: str, num_classes: int) -> nn.Module:
    key = model_name.lower()
    if key not in MODELS:
        available = ", ".join(MODELS.keys())
        raise ValueError(f"Không tìm thấy kiến trúc '{model_name}'. Các model khả dụng: {available}")
    return MODELS[key](num_classes=num_classes)
