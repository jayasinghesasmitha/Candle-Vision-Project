"""Step 4: the neural networks."""
import torch
from torch import nn


class CandleCNN(nn.Module):
    """A small CNN trained from scratch, about 0.13 million weights."""

    def __init__(self, width, dropout=0.5):
        super().__init__()

        def block(inp, out, pool):
            return nn.Sequential(
                nn.Conv2d(inp, out, kernel_size=(5, 3), padding=(2, 1), bias=False),
                nn.BatchNorm2d(out),
                nn.LeakyReLU(0.01, inplace=True),
                nn.MaxPool2d(pool),
            )

        self.features = nn.Sequential(
            block(3, 16, (2, 2)),
            block(16, 32, (2, 2)),
            block(32, 64, (2, 2)),
            block(64, 96, (2, 1)),
        )
        # Keep the left-to-right position: the newest candles matter more than the oldest.
        self.pool = nn.AdaptiveAvgPool2d((2, width // 8))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(96 * 2 * (width // 8), 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x))).squeeze(1)   # one raw score (logit) per image


class CandleResNet(nn.Module):
    """Transfer learning: ResNet-18 already trained on photos, with a new last layer."""

    def __init__(self, dropout=0.5, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.net.fc.in_features, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.features = self.net.layer4   # used by Grad-CAM

    def forward(self, x):
        x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        return self.net((x - self.mean) / self.std).squeeze(1)


def build_model(cfg, pretrained=True):
    if cfg.model == "cnn":
        return CandleCNN(cfg.window * cfg.candle_px, cfg.dropout)
    if cfg.model == "resnet18":
        return CandleResNet(cfg.dropout, pretrained)
    raise ValueError(f"Unknown model: {cfg.model}")


def save_checkpoint(path, cfg, states, zones, metrics=None):
    torch.save({"config": cfg.to_dict(), "states": states, "zones": zones, "metrics": metrics or {}}, path)


def load_checkpoint(path, device="cpu"):
    from .config import Config
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**ck["config"])
    models = []
    for state in ck["states"]:
        m = build_model(cfg, pretrained=False)
        m.load_state_dict(state)
        models.append(m.to(device).eval())
    return cfg, models, ck
