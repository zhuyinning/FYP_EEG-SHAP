"""Stage 10 (Week 6): Lightweight 2D CNN architecture for EEG time-frequency classification.

Defines SpectrogramCNN2D:
  - 3 convolutional blocks (3x3, padding=1, bias=False + BatchNorm2d + ReLU): 21 -> 16 -> 32 -> 64
  - 2x2 MaxPool2d after Block 1 and Block 2; Block 3 preserves spatial resolution (5x3 for STFT)
  - Global Average Pooling (AdaptiveAvgPool2d((1, 1))) -> 64-dim vector (works for both STFT & CWT)
  - Classifier head: Dropout(0.3) -> Linear(64, 2) outputting raw logits [B, 2]

Trainable parameters: 26,418 with BatchNorm (default), 26,194 without.
"""
from pathlib import Path
import json
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent


def load_week6_config(path: Path = None) -> dict:
    cfg_path = Path(path) if path is not None else BASE / "week6_config.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


class ConvBlock2D(nn.Module):
    """Conv2d (bias=False) -> optional BatchNorm2d -> ReLU -> optional MaxPool2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        use_pool: bool = True,
        pool_kernel_size: int = 2,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel_size) if use_pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x


class SpectrogramCNN2D(nn.Module):
    """Lightweight 3-block 2D CNN for multi-channel EEG spectrogram classification."""

    def __init__(
        self,
        in_channels: int = 21,
        num_classes: int = 2,
        conv_channels: tuple = (16, 32, 64),
        kernel_size: int = 3,
        padding: int = 1,
        pool_after_blocks: tuple = (True, True, False),
        pool_kernel_size: int = 2,
        dropout: float = 0.3,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        if len(conv_channels) != len(pool_after_blocks):
            raise ValueError("conv_channels and pool_after_blocks must have equal length")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.blocks = nn.ModuleList()

        prev_c = in_channels
        for out_c, use_pool in zip(conv_channels, pool_after_blocks):
            self.blocks.append(
                ConvBlock2D(
                    in_channels=prev_c,
                    out_channels=out_c,
                    kernel_size=kernel_size,
                    padding=padding,
                    use_pool=use_pool,
                    use_batchnorm=use_batchnorm,
                    pool_kernel_size=pool_kernel_size,
                )
            )
            prev_c = out_c

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(prev_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


def build_model(cfg: dict = None) -> SpectrogramCNN2D:
    if cfg is None:
        cfg = load_week6_config()
    icfg = cfg["input"]
    acfg = cfg["architecture"]
    return SpectrogramCNN2D(
        in_channels=int(icfg["in_channels"]),
        num_classes=int(icfg["num_classes"]),
        conv_channels=tuple(int(c) for c in acfg["conv_channels"]),
        kernel_size=int(acfg["kernel_size"]),
        padding=int(acfg["padding"]),
        pool_after_blocks=tuple(bool(p) for p in acfg["pool_after_blocks"]),
        pool_kernel_size=int(acfg["pool_kernel_size"]),
        dropout=float(acfg["dropout"]),
        use_batchnorm=acfg["use_batchnorm"],
    )


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def trace_architecture(model: SpectrogramCNN2D, input_shape: tuple) -> list:
    """Trace exact per-layer input/output shapes and trainable parameter counts under eval()+no_grad()."""
    was_training = model.training
    model.eval()
    rows = []

    with torch.no_grad():
        x = torch.zeros(input_shape, dtype=torch.float32)
        rows.append(
            {
                "stage": "Input",
                "layer_type": "Spectrogram Tensor [B, C, F, T]",
                "input_shape": str(list(x.shape)),
                "output_shape": str(list(x.shape)),
                "trainable_params": 0,
            }
        )
        for idx, block in enumerate(model.blocks, start=1):
            in_s = list(x.shape)
            x = block.conv(x)
            conv_params = sum(p.numel() for p in block.conv.parameters() if p.requires_grad)
            rows.append(
                {
                    "stage": f"Block {idx} - Conv2d",
                    "layer_type": f"Conv2d({block.conv.in_channels}->{block.conv.out_channels}, k=3, pad=1, bias=False)",
                    "input_shape": str(in_s),
                    "output_shape": str(list(x.shape)),
                    "trainable_params": int(conv_params),
                }
            )
            if isinstance(block.bn, nn.BatchNorm2d):
                in_s = list(x.shape)
                x = block.bn(x)
                bn_params = sum(p.numel() for p in block.bn.parameters() if p.requires_grad)
                rows.append(
                    {
                        "stage": f"Block {idx} - BatchNorm2d",
                        "layer_type": f"BatchNorm2d({block.bn.num_features})",
                        "input_shape": str(in_s),
                        "output_shape": str(list(x.shape)),
                        "trainable_params": int(bn_params),
                    }
                )
            in_s = list(x.shape)
            x = block.act(x)
            rows.append(
                {
                    "stage": f"Block {idx} - ReLU",
                    "layer_type": "ReLU(inplace=True)",
                    "input_shape": str(in_s),
                    "output_shape": str(list(x.shape)),
                    "trainable_params": 0,
                }
            )
            if not isinstance(block.pool, nn.Identity):
                in_s = list(x.shape)
                x = block.pool(x)
                rows.append(
                    {
                        "stage": f"Block {idx} - MaxPool2d",
                        "layer_type": f"MaxPool2d(k={block.pool.kernel_size})",
                        "input_shape": str(in_s),
                        "output_shape": str(list(x.shape)),
                        "trainable_params": 0,
                    }
                )

        in_s = list(x.shape)
        x = model.global_pool(x)
        rows.append(
            {
                "stage": "Global Avg Pool",
                "layer_type": "AdaptiveAvgPool2d((1, 1))",
                "input_shape": str(in_s),
                "output_shape": str(list(x.shape)),
                "trainable_params": 0,
            }
        )
        in_s = list(x.shape)
        x = model.flatten(x)
        rows.append(
            {
                "stage": "Flatten",
                "layer_type": "Flatten(start_dim=1)",
                "input_shape": str(in_s),
                "output_shape": str(list(x.shape)),
                "trainable_params": 0,
            }
        )
        in_s = list(x.shape)
        x = model.dropout(x)
        rows.append(
            {
                "stage": "Dropout",
                "layer_type": f"Dropout(p={model.dropout.p})",
                "input_shape": str(in_s),
                "output_shape": str(list(x.shape)),
                "trainable_params": 0,
            }
        )
        in_s = list(x.shape)
        x = model.classifier(x)
        lin_params = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
        rows.append(
            {
                "stage": "Classifier (Logits)",
                "layer_type": f"Linear({model.classifier.in_features}->{model.classifier.out_features})",
                "input_shape": str(in_s),
                "output_shape": str(list(x.shape)),
                "trainable_params": int(lin_params),
            }
        )

    if was_training:
        model.train()
    return rows


if __name__ == "__main__":
    cfg = load_week6_config()
    model = build_model(cfg)
    pcounts = count_parameters(model)
    print(f"Model: {cfg['architecture']['name']} | Trainable params: {pcounts['trainable_params']:,}")
    for r in trace_architecture(model, (16, 21, 21, 13)):
        print(f"  {r['stage']:22s} | {r['output_shape']:18s} | params={r['trainable_params']}")
