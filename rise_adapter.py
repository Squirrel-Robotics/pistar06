"""Small adapter around the released RISE Pi0.5 value architecture."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


def import_transformers_with_hub_compat() -> None:
    """Bypass an overly strict metadata gate without modifying the shared env.

    The server carries a newer huggingface-hub build than Transformers 4.53.2
    declares. Import Transformers once while reporting a compatible metadata
    version, then restore importlib.metadata immediately. Runtime API
    incompatibilities are intentionally not hidden and will still fail loudly.
    """
    if "transformers" in sys.modules:
        return
    original_version = importlib.metadata.version

    def compatible_version(distribution_name: str) -> str:
        if distribution_name.lower().replace("_", "-") == "huggingface-hub":
            return "0.33.4"
        return original_version(distribution_name)

    importlib.metadata.version = compatible_version
    try:
        import transformers  # noqa: F401
    finally:
        importlib.metadata.version = original_version


def install_disabled_kornia_stub() -> None:
    """Provide import symbols for RISE when optional blur augmentation is off."""
    try:
        import kornia.augmentation  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class DisabledAugmentation:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("kornia augmentation was requested but kornia is not installed")

    augmentation = types.ModuleType("kornia.augmentation")
    augmentation.AugmentationSequential = DisabledAugmentation
    augmentation.RandomMedianBlur = DisabledAugmentation
    augmentation.RandomMotionBlur = DisabledAugmentation
    kornia = types.ModuleType("kornia")
    kornia.augmentation = augmentation
    sys.modules["kornia"] = kornia
    sys.modules["kornia.augmentation"] = augmentation


def import_rise(rise_root: str):
    import_transformers_with_hub_compat()
    install_disabled_kornia_stub()
    root = Path(rise_root)
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))
    from openpi_value import transforms
    from openpi_value.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks
    from openpi_value.training import config as training_config
    from openpi_value.training import data_loader

    return SimpleNamespace(
        transforms=transforms,
        PI0Pytorch=PI0Pytorch,
        make_att_2d_masks=make_att_2d_masks,
        training_config=training_config,
        data_loader=data_loader,
    )


def instantiate_eager_model(model_class, model_config):
    """Construct PI0Pytorch without wrapping unused action sampling in compile."""
    original_compile = torch.compile
    torch.compile = lambda function, *args, **kwargs: function
    try:
        return model_class(model_config)
    finally:
        torch.compile = original_compile


def build_config(
    settings: dict[str, Any],
    *,
    split: str,
    batch_size: int | None = None,
    drop_last: bool = True,
):
    rise = import_rise(settings["rise_root"])
    cfg = rise.training_config
    transforms = rise.transforms
    base = cfg.get_config("value_release")
    model = dataclasses.replace(
        base.model,
        action_horizon=1,
        with_value_head=True,
        loss_action_weight=0.0,
        loss_value_weight=1.0,
        loss_value_use_bce=False,
        exist_negative_progress=True,
        value_TD_learning=False,
        discrete_state_input=False,
        apply_blur_visual_aug=False,
        apply_shape_visual_aug=False,
    )
    data = cfg.LerobotCustomAgilexDataConfig(
        repo_id=settings["dataset_root"],
        assets=cfg.AssetsConfig(
            assets_dir=str(Path(__file__).resolve().parent / "assets"),
            asset_id="unused_skip_norm_stats",
        ),
        default_prompt=settings["task_prompt"],
        use_delta_joint_actions=False,
        base_config=cfg.DataConfig(prompt_from_task=True),
        repack_transforms=transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "images": {
                            "top_head": "observation.images.head_cam_h",
                            "hand_left": "observation.images.wrist_cam_l",
                            "hand_right": "observation.images.wrist_cam_r",
                            "fut_1_top_head": "fut_1_observation.images.head_cam_h",
                            "fut_1_hand_left": "fut_1_observation.images.wrist_cam_l",
                            "fut_1_hand_right": "fut_1_observation.images.wrist_cam_r"
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                        "episode_length": "episode_length",
                        "frame_index": "frame_index",
                        "frame_index_progress": "frame_index_progress",
                        "is_failure_data": "is_failure_data",
                        "episode_index": "episode_index"
                    }
                )
            ]
        ),
    )
    return dataclasses.replace(
        base,
        name="kuavo_semantic_value_v1",
        exp_name="semantic_value_v1",
        model=model,
        data=data,
        pytorch_weight_path=settings["base_checkpoint"],
        batch_size=batch_size or int(settings["batch_size"]),
        num_workers=int(settings["num_workers"]),
        split=split,
        n_future=1,
        skip_norm_stats=True,
        wandb_enabled=False,
        drop_last=drop_last,
    )


def make_loader(
    settings: dict[str, Any],
    *,
    split: str,
    shuffle: bool,
    num_batches=None,
    drop_last: bool = True,
):
    rise = import_rise(settings["rise_root"])
    config = build_config(settings, split=split, drop_last=drop_last)
    return rise.data_loader.create_data_loader(
        config,
        shuffle=shuffle,
        num_batches=num_batches,
        skip_norm_stats=True,
        framework="pytorch",
    ), config


def move_observation(observation, device: torch.device):
    updates = {}
    for name, value in vars(observation).items():
        if isinstance(value, torch.Tensor):
            updates[name] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            updates[name] = {
                key: item.to(device, non_blocking=True) if isinstance(item, torch.Tensor) else item
                for key, item in value.items()
            }
    return dataclasses.replace(observation, **updates)


def future_observation(observation, observation_cls):
    fields = {key: value for key, value in vars(observation).items() if key != "images"}
    images = {}
    for camera in ("base", "left_wrist", "right_wrist"):
        images[f"{camera}_0_rgb"] = observation.images[f"{camera}_1_rgb"]
    fields["image"] = images
    fields["image_mask"] = fields.pop("image_masks")
    return observation_cls.from_dict(fields)


@torch.no_grad()
def encode_value_features(model, observation, *, make_att_2d_masks):
    images, image_masks, language, language_masks, state = model._preprocess_observation(
        observation, train=False
    )
    batch = state.shape[0]
    device = state.device
    noise = torch.zeros(
        batch,
        model.config.action_horizon,
        model.config.action_dim,
        device=device,
        dtype=model.action_in_proj.weight.dtype,
    )
    time = torch.full(
        (batch,),
        0.5,
        device=device,
        dtype=model.time_mlp_in.weight.dtype,
    )
    prefix, prefix_pad, prefix_att = model.embed_prefix(images, image_masks, language, language_masks)
    suffix, suffix_pad, suffix_att, adarms = model.embed_suffix(state, noise, time)
    if model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        prefix = prefix.to(torch.bfloat16)
        suffix = suffix.to(torch.bfloat16)
    pad = torch.cat([prefix_pad, suffix_pad], dim=1)
    att = torch.cat([prefix_att, suffix_att], dim=1)
    att_2d = make_att_2d_masks(pad, att)
    positions = torch.cumsum(pad, dim=1) - 1
    att_4d = model._prepare_attention_masks_4d(att_2d)
    (_, suffix_output), _ = model.paligemma_with_expert.forward(
        attention_mask=att_4d,
        position_ids=positions,
        past_key_values=None,
        inputs_embeds=[prefix, suffix],
        use_cache=False,
        adarms_cond=[None, adarms],
    )
    return suffix_output[:, 0, :].float()
