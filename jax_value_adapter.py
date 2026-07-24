#!/usr/bin/env python3
"""JAX/OpenPI helpers for training a frozen-backbone value head."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


METADATA_KEYS = (
    "episode_index",
    "frame_index",
    "index",
    "timestamp",
    "timestamp_ns",
    "task_index",
)


def load_settings(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def import_openpi(openpi_root: str):
    root = Path(openpi_root).expanduser().resolve()
    src = root / "src"
    for entry in (str(src), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    from openpi import transforms
    from openpi.models import model as model_lib
    from openpi.models import pi0
    from openpi.models import pi0_config
    from openpi.models import tokenizer as tokenizer_lib
    from openpi.policies import kuavo_policy
    from openpi.shared import image_tools
    from openpi.training import config as training_config
    from openpi.training import data_loader

    return SimpleNamespace(
        transforms=transforms,
        model_lib=model_lib,
        pi0=pi0,
        pi0_config=pi0_config,
        tokenizer_lib=tokenizer_lib,
        kuavo_policy=kuavo_policy,
        image_tools=image_tools,
        training_config=training_config,
        data_loader=data_loader,
    )


def jax_checkpoint_dir(settings: dict[str, Any]) -> Path:
    return Path(settings.get("jax_base_checkpoint") or settings["base_checkpoint"])


def jax_params_path(settings: dict[str, Any]) -> Path:
    explicit = settings.get("jax_params_path")
    if explicit:
        return Path(explicit)
    checkpoint = jax_checkpoint_dir(settings)
    return checkpoint / "params" if checkpoint.is_dir() else checkpoint


def jax_assets_dir(settings: dict[str, Any]) -> Path:
    explicit = settings.get("jax_assets_dir")
    if explicit:
        return Path(explicit)
    checkpoint = jax_checkpoint_dir(settings)
    return checkpoint / "assets" if checkpoint.is_dir() else Path(settings.get("assets_dir", "assets"))


def infer_asset_id(assets_dir: Path) -> str | None:
    if not assets_dir.exists():
        return None
    candidates = [p.name for p in assets_dir.iterdir() if p.is_dir() and (p / "norm_stats.json").exists()]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _parse_image(image) -> np.ndarray:
    image = _to_numpy(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255.0 * image).clip(0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    return image


def _sequence_item(value, index: int, *, has_sequence: bool = True) -> np.ndarray:
    array = _to_numpy(value)
    if has_sequence and array.ndim >= 1 and array.shape[0] >= index + 1:
        return array[index]
    return array


def _maybe_scalar(value):
    array = _to_numpy(value)
    if array.shape == ():
        return array
    return array


@dataclasses.dataclass(frozen=True)
class SplitKuavoValueInputs:
    """Convert a LeRobot sample with optional [current, next] observations to OpenPI input dicts."""

    action_dim: int = 24
    state_dim: int = 24
    include_next: bool = True
    metadata_keys: tuple[str, ...] = METADATA_KEYS

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        state_seq = data["observation.state"]
        current_state = _sequence_item(state_seq, 0, has_sequence=self.include_next).astype(np.float32)[..., : self.state_dim]
        next_state = _sequence_item(state_seq, 1, has_sequence=self.include_next).astype(np.float32)[..., : self.state_dim]

        result: dict[str, Any] = {
            "state": current_state,
            "image": {
                "base_0_rgb": _parse_image(_sequence_item(data["observation.images.head_cam_h"], 0, has_sequence=self.include_next)),
                "left_wrist_0_rgb": _parse_image(_sequence_item(data["observation.images.wrist_cam_l"], 0, has_sequence=self.include_next)),
                "right_wrist_0_rgb": _parse_image(_sequence_item(data["observation.images.wrist_cam_r"], 0, has_sequence=self.include_next)),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "next_state": next_state,
            "next_image": {
                "base_0_rgb": _parse_image(_sequence_item(data["observation.images.head_cam_h"], 1, has_sequence=self.include_next)),
                "left_wrist_0_rgb": _parse_image(_sequence_item(data["observation.images.wrist_cam_l"], 1, has_sequence=self.include_next)),
                "right_wrist_0_rgb": _parse_image(_sequence_item(data["observation.images.wrist_cam_r"], 1, has_sequence=self.include_next)),
            },
            "next_image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "action" in data:
            result["actions"] = _to_numpy(data["action"]).astype(np.float32)[..., : self.action_dim]
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            result["prompt"] = prompt
        for key in self.metadata_keys:
            if key in data:
                result[key] = _maybe_scalar(data[key])
        return result


@dataclasses.dataclass(frozen=True)
class NormalizeValueObservations:
    norm_stats: Any | None
    use_quantiles: bool = True

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.norm_stats is None:
            return data
        result = dict(data)
        if "state" in self.norm_stats:
            result["state"] = self._normalize_array(result["state"], self.norm_stats["state"])
            result["next_state"] = self._normalize_array(result["next_state"], self.norm_stats["state"])
        if "actions" in result and "actions" in self.norm_stats:
            result["actions"] = self._normalize_array(result["actions"], self.norm_stats["actions"])
        return result

    def _normalize_array(self, value: np.ndarray, stats) -> np.ndarray:
        value = np.asarray(value, dtype=np.float32)
        if self.use_quantiles:
            q01 = np.asarray(stats.q01, dtype=np.float32)
            q99 = np.asarray(stats.q99, dtype=np.float32)
            dim = min(q01.shape[-1], value.shape[-1])
            normalized = (value[..., :dim] - q01[..., :dim]) / (q99[..., :dim] - q01[..., :dim] + 1e-6)
            normalized = normalized * 2.0 - 1.0
        else:
            mean = np.asarray(stats.mean, dtype=np.float32)
            std = np.asarray(stats.std, dtype=np.float32)
            dim = min(mean.shape[-1], value.shape[-1])
            normalized = (value[..., :dim] - mean[..., :dim]) / (std[..., :dim] + 1e-6)
        if dim < value.shape[-1]:
            normalized = np.concatenate([normalized, value[..., dim:]], axis=-1)
        return normalized.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class ResizeValueImages:
    height: int = 224
    width: int = 224

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        from openpi.shared import image_tools

        data["image"] = {key: image_tools.resize_with_pad(value, self.height, self.width) for key, value in data["image"].items()}
        data["next_image"] = {
            key: image_tools.resize_with_pad(value, self.height, self.width) for key, value in data["next_image"].items()
        }
        return data


@dataclasses.dataclass(frozen=True)
class PadValueStatesAndActions:
    model_action_dim: int

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        from openpi import transforms

        data["state"] = transforms.pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        data["next_state"] = transforms.pad_to_dim(data["next_state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = transforms.pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


def build_jax_model_config(settings: dict[str, Any], openpi):
    config_name = settings.get("jax_config_name", "pi05_kuavo_eef_dexhand")
    base = openpi.training_config.get_config(config_name)
    return dataclasses.replace(
        base.model,
        pi05=True,
        action_dim=int(settings.get("jax_model_action_dim", 32)),
        action_horizon=int(settings.get("jax_action_horizon", 50)),
        discrete_state_input=bool(settings.get("jax_discrete_state_input", False)),
    )


def build_value_data_config(settings: dict[str, Any], openpi, model_config, *, include_next: bool = True):
    cfg = openpi.training_config
    transforms = openpi.transforms
    kuavo_policy = openpi.kuavo_policy

    assets_dir = jax_assets_dir(settings)
    asset_id = settings.get("jax_asset_id") or infer_asset_id(assets_dir)
    base_factory = cfg.LeRobotKuavoDataConfig(
        repo_id=settings["dataset_root"],
        assets=cfg.AssetsConfig(assets_dir=str(assets_dir), asset_id=asset_id),
        default_prompt=settings.get("task_prompt"),
        use_delta_eef_actions=bool(settings.get("jax_use_delta_eef_actions", True)),
        action_dim=int(settings.get("jax_data_action_dim", kuavo_policy.KUAVO_EEF_ACTION_DIM)),
        base_config=cfg.DataConfig(prompt_from_task=True),
    )
    base_data = base_factory.create_base_config(Path.cwd(), model_config)

    data_action_dim = int(settings.get("jax_data_action_dim", kuavo_policy.KUAVO_EEF_ACTION_DIM))
    state_dim = int(settings.get("jax_state_dim", data_action_dim))
    data_transforms = [
        SplitKuavoValueInputs(action_dim=data_action_dim, state_dim=state_dim, include_next=include_next),
    ]
    if bool(settings.get("jax_use_delta_eef_actions", True)):
        if data_action_dim == kuavo_policy.KUAVO_JOINT_ACTION_DIM:
            delta_mask = transforms.make_bool_mask(7, -3, 7, -3)
        else:
            delta_mask = transforms.make_bool_mask(18, -6)
        data_transforms.append(transforms.DeltaActions(delta_mask))
    data_transforms.extend(
        [
            NormalizeValueObservations(base_data.norm_stats, use_quantiles=base_data.use_quantile_norm),
            ResizeValueImages(224, 224),
            transforms.TokenizePrompt(
                openpi.tokenizer_lib.PaligemmaTokenizer(model_config.max_token_len),
                discrete_state_input=bool(getattr(model_config, "discrete_state_input", False)),
            ),
            PadValueStatesAndActions(model_config.action_dim),
        ]
    )

    return dataclasses.replace(
        base_data,
        repack_transforms=transforms.Group(),
        data_transforms=transforms.Group(inputs=data_transforms),
        model_transforms=transforms.Group(),
        action_sequence_keys=("action",),
    )


def make_value_dataset(settings: dict[str, Any], openpi, model_config, *, include_next: bool = True):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    data_config = build_value_data_config(settings, openpi, model_config, include_next=include_next)
    dataset_meta = LeRobotDatasetMetadata(settings["dataset_root"])
    next_offset = int(settings.get("jax_td_next_frame_offset", 1))
    action_horizon = int(model_config.action_horizon)
    delta_timestamps = {
        "action": [t / dataset_meta.fps for t in range(action_horizon)],
    }
    if include_next:
        for key in (
            "observation.images.head_cam_h",
            "observation.images.wrist_cam_l",
            "observation.images.wrist_cam_r",
            "observation.state",
        ):
            delta_timestamps[key] = [0.0, next_offset / dataset_meta.fps]

    dataset = LeRobotDataset(settings["dataset_root"], delta_timestamps=delta_timestamps)
    if data_config.prompt_from_task:
        dataset = openpi.data_loader.TransformedDataset(
            dataset,
            [openpi.transforms.PromptFromLeRobotTask(dataset_meta.tasks)],
        )
    dataset = openpi.data_loader.TransformedDataset(
        dataset,
        [
            *data_config.data_transforms.inputs,
            *data_config.model_transforms.inputs,
        ],
    )
    return dataset, data_config


class ValueDataLoader:
    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        shuffle: bool,
        num_batches: int | None,
        num_workers: int,
        seed: int,
        drop_last: bool,
        framework: str = "jax",
    ):
        import torch

        self._num_batches = num_batches
        self._framework = framework
        generator = torch.Generator()
        generator.manual_seed(seed)
        self._loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            collate_fn=self._collate_fn,
            drop_last=drop_last,
            generator=generator,
        )

    @staticmethod
    def _collate_fn(items):
        import jax

        return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)

    def __iter__(self):
        import jax
        import jax.numpy as jnp
        import torch

        yielded = 0
        while True:
            for batch in self._loader:
                if self._num_batches is not None and yielded >= self._num_batches:
                    return
                yielded += 1
                if self._framework == "jax":
                    yield jax.tree.map(jnp.asarray, batch)
                elif self._framework == "torch":
                    yield jax.tree.map(torch.as_tensor, batch)
                else:
                    yield batch
            if self._num_batches is not None:
                return


def make_value_loader(
    settings: dict[str, Any],
    openpi,
    model_config,
    *,
    batch_size: int | None = None,
    shuffle: bool,
    num_batches: int | None = None,
    num_workers: int | None = None,
    drop_last: bool = True,
    framework: str = "jax",
    include_next: bool = True,
):
    dataset, data_config = make_value_dataset(settings, openpi, model_config, include_next=include_next)
    loader = ValueDataLoader(
        dataset,
        batch_size=batch_size or int(settings["batch_size"]),
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=int(settings["num_workers"] if num_workers is None else num_workers),
        seed=int(settings.get("seed", 42)),
        drop_last=drop_last,
        framework=framework,
    )
    return loader, data_config


def batch_to_observation(openpi, batch: dict[str, Any]):
    return openpi.model_lib.Observation.from_dict(
        {
            "image": dict(batch["image"]),
            "image_mask": dict(batch["image_mask"]),
            "state": batch["state"],
            "tokenized_prompt": batch.get("tokenized_prompt"),
            "tokenized_prompt_mask": batch.get("tokenized_prompt_mask"),
        }
    )


def batch_to_next_observation(openpi, batch: dict[str, Any]):
    return openpi.model_lib.Observation.from_dict(
        {
            "image": dict(batch["next_image"]),
            "image_mask": dict(batch["next_image_mask"]),
            "state": batch["next_state"],
            "tokenized_prompt": batch.get("tokenized_prompt"),
            "tokenized_prompt_mask": batch.get("tokenized_prompt_mask"),
        }
    )


def flat_indices(labels, batch: dict[str, Any]) -> np.ndarray:
    import jax

    episode = np.asarray(jax.device_get(batch["episode_index"]), dtype=np.int64).reshape(-1)
    frame = np.asarray(jax.device_get(batch["frame_index"]), dtype=np.int64).reshape(-1)
    return np.asarray(labels["episode_offsets"], dtype=np.int64)[episode] + frame


def targets_from_batch(labels, batch: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    import jax.numpy as jnp

    index = flat_indices(labels, batch)
    sample_weight = labels["sample_weight"][index] if "sample_weight" in labels.files else np.ones_like(labels["reward"][index])
    targets = {
        "reward": jnp.asarray(labels["reward"][index], dtype=jnp.float32)[:, None],
        "done": jnp.asarray(labels["done"][index], dtype=jnp.float32)[:, None],
        "progress": jnp.asarray(labels["progress"][index], dtype=jnp.float32)[:, None],
        "sample_weight": jnp.asarray(sample_weight, dtype=jnp.float32)[:, None],
    }
    return targets, index
