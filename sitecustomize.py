"""Process-wide compatibility for this project and spawned DataLoader workers.

Activate only by adding /home/user02/zyf/value_model to PYTHONPATH. No shared
environment files are modified.
"""

from __future__ import annotations

import importlib.metadata
import sys
import types


_original_version = importlib.metadata.version


def _compatible_version(distribution_name: str) -> str:
    if distribution_name.lower().replace("_", "-") == "huggingface-hub":
        return "0.33.4"
    return _original_version(distribution_name)


importlib.metadata.version = _compatible_version


try:
    import kornia.augmentation  # noqa: F401
except ModuleNotFoundError:
    class _DisabledAugmentation:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("kornia augmentation is disabled and kornia is not installed")

    _augmentation = types.ModuleType("kornia.augmentation")
    _augmentation.AugmentationSequential = _DisabledAugmentation
    _augmentation.RandomMedianBlur = _DisabledAugmentation
    _augmentation.RandomMotionBlur = _DisabledAugmentation
    _kornia = types.ModuleType("kornia")
    _kornia.augmentation = _augmentation
    sys.modules["kornia"] = _kornia
    sys.modules["kornia.augmentation"] = _augmentation
