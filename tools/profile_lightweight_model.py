
from __future__ import annotations

import argparse
from typing import Dict, Tuple

import torch
import torch.nn as nn

from models.network_lightweight import SegLineV2Lightweight
from models.head_dynamic_align import DynamicAlignedBoundaryHead


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def estimate_model_size(params: int, dtype_bytes: int = 4) -> float:
    return params * dtype_bytes / (1024 ** 2)


def compute_flops(model: nn.Module, input_size: Tuple[int, int, int, int]) -> Tuple[int, bool]:
    try:
        from thop import profile

        dummy = torch.randn(*input_size, device=next(model.parameters()).device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return int(flops), True
    except ImportError:
        return 0, False


def build_model(head: str, num_classes: int, head_dim: int) -> SegLineV2Lightweight:
    model = SegLineV2Lightweight(num_classes=num_classes, head_dim=head_dim)
    if head == "dynamic":
        model.head = DynamicAlignedBoundaryHead(
            in_channels=[model.decoder.decoder_dim] * 4,
            num_classes=num_classes,
            hidden_dim=head_dim,
            return_boundary=False,
        )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile SegLine-v2 lightweight models")
    parser.add_argument("--head", choices=["baseline", "dynamic"], default="dynamic",
                        help="Select segmentation head variant")
    parser.add_argument("--input", nargs=2, type=int, default=[512, 512],
                        metavar=("H", "W"), help="Input resolution")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                        help="Device for FLOP profiling")
    parser.add_argument("--batch", type=int, default=1, help="Batch size for dummy input")
    parser.add_argument("--classes", type=int, default=1, help="Number of output classes")
    parser.add_argument("--head-dim", type=int, default=64, help="Hidden dimension inside the head")
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    model = build_model(args.head, num_classes=args.classes, head_dim=args.head_dim)
    model.to(device)
    model.eval()

    total_params = count_parameters(model)
    head_params = count_parameters(model.head)
    flops, has_flops = compute_flops(model, (args.batch, 3, args.input[0], args.input[1]))

    print("\n=== SegLine-v2 Lightweight Profiling ===")
    print(f"Head variant       : {args.head}")
    print(f"Input resolution   : {args.input[0]} x {args.input[1]}")
    print(f"Total parameters   : {total_params:,} ({total_params/1e6:.3f} M)")
    print(f"Head parameters    : {head_params:,} ({head_params/1e6:.3f} M)")
    print(f"Model size (FP32)  : {estimate_model_size(total_params):.2f} MB")
    print(f"Model size (FP16)  : {estimate_model_size(total_params, dtype_bytes=2):.2f} MB")
    print(f"Model size (INT8)  : {estimate_model_size(total_params, dtype_bytes=1):.2f} MB")

    if has_flops:
        print(f"FLOPs (thop)       : {flops/1e9:.3f} GFLOPs")
    else:
        print("FLOPs (thop)       : thop not installed, install via `pip install thop` for FLOP counts")

    print("======================================\n")


if __name__ == "__main__":
    main()


