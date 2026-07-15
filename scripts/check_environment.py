#!/usr/bin/env python3
"""Fail-fast check for the remote E3 environment."""

from __future__ import annotations

import importlib.metadata
import platform
import sys


def main() -> int:
    print(f"python={platform.python_version()}")
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed")
        return 1
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable to PyTorch")
        return 1
    print(f"gpu={torch.cuda.get_device_name(0)}")
    try:
        version = importlib.metadata.version("gsplat")
        from gsplat.rendering import rasterization  # noqa: F401
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        print(f"ERROR: gsplat import failed: {exc}")
        return 1
    print(f"gsplat={version}")
    print("environment_check=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
