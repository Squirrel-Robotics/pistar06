#!/usr/bin/env python3
"""Generate deterministic frame values and RISE-style action advantages."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist

from rise_adapter import (
    encode_value_features,
    import_rise,
    instantiate_eager_model,
    make_loader,
    move_observation,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Inference-only global batch size; must be divisible by world size.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Directly evaluate every Nth frame; reward and episode boundary frames are always evaluated.",
    )
    parser.add_argument(
        "--advantage-horizon",
        type=int,
        default=50,
        help="Number of future frames used to average V_future - V_now.",
    )
    parser.add_argument(
        "--advantage-negative-quantile",
        type=float,
        default=0.20,
        help="Finite advantage quantile labeled negative.",
    )
    parser.add_argument(
        "--advantage-positive-quantile",
        type=float,
        default=0.70,
        help="Finite advantage quantile labeled positive.",
    )
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be at least 1")
    if args.advantage_horizon < 1:
        raise ValueError("--advantage-horizon must be at least 1")
    if not 0.0 <= args.advantage_negative_quantile <= args.advantage_positive_quantile <= 1.0:
        raise ValueError("advantage quantiles must satisfy 0 <= negative <= positive <= 1")
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.batch_size:
        settings["batch_size"] = args.batch_size
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if int(settings["batch_size"]) % world_size:
        raise ValueError("--batch-size must be divisible by the distributed world size")
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        device = torch.device("cuda", local_rank)
    elif args.device:
        settings["device"] = args.device
        device = torch.device(settings["device"])
        torch.cuda.set_device(device)
    else:
        device = torch.device(settings["device"])
        torch.cuda.set_device(device)

    labels = np.load(settings["labels_path"], mmap_mode="r")
    total_frames = int(labels["episode_offsets"][-1])
    local_batch_size = int(settings["batch_size"]) // world_size
    samples_per_rank = math.ceil(total_frames / world_size)
    full_epoch_batches = math.ceil(samples_per_rank / local_batch_size)
    inference_batches = args.max_batches or full_epoch_batches
    loader, config = make_loader(
        settings,
        split="all",
        shuffle=False,
        num_batches=inference_batches,
        drop_last=False,
    )
    rise = import_rise(settings["rise_root"])
    model = instantiate_eager_model(rise.PI0Pytorch, config.model)
    base = Path(settings["base_checkpoint"])
    safetensors.torch.load_model(
        model, base / "model.safetensors" if base.is_dir() else base, strict=False
    )
    model.to(device=device, dtype=torch.bfloat16)
    model.value_head.float()
    safetensors.torch.load_model(
        model.value_head, Path(args.checkpoint) / "value_head.safetensors", strict=True
    )
    model.eval()

    offsets_gpu = torch.as_tensor(labels["episode_offsets"], device=device, dtype=torch.long)
    offsets_cpu = labels["episode_offsets"]
    reward_cpu = labels["reward"]
    local_indices = []
    local_values = []
    with torch.no_grad():
        for batch_index, (observation, _) in enumerate(loader):
            episode_cpu = observation.episode_index.long().reshape(-1).numpy()
            frame_cpu = observation.frame_index.long().reshape(-1).numpy()
            flat_cpu = offsets_cpu[episode_cpu] + frame_cpu
            if args.frame_stride > 1:
                episode_length = observation.episode_length.long().reshape(-1).numpy()
                keep = (
                    (frame_cpu % args.frame_stride == 0)
                    | (frame_cpu == 0)
                    | (frame_cpu == episode_length - 1)
                    | (reward_cpu[flat_cpu] != 0)
                )
                keep_tensor = torch.from_numpy(keep)
                updates = {}
                for name, value in vars(observation).items():
                    if isinstance(value, torch.Tensor):
                        updates[name] = value[keep_tensor]
                    elif isinstance(value, dict):
                        updates[name] = {
                            key: item[keep_tensor] if isinstance(item, torch.Tensor) else item
                            for key, item in value.items()
                        }
                observation = dataclasses.replace(observation, **updates)
            observation = move_observation(observation, device)
            features = encode_value_features(
                model, observation, make_att_2d_masks=rise.make_att_2d_masks
            )
            prediction = model.value_head(features).squeeze(1).cpu().numpy()
            flat = (
                offsets_gpu[observation.episode_index.long().reshape(-1)]
                + observation.frame_index.long().reshape(-1)
            ).cpu().numpy()
            local_indices.append(flat.astype(np.int64, copy=False))
            local_values.append(prediction.astype(np.float32, copy=False))
            if batch_index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "rank": rank,
                            "batch": batch_index,
                            "batches": inference_batches,
                            "predictions": int(sum(len(x) for x in local_indices)),
                        }
                    ),
                    flush=True,
                )

    indices = np.concatenate(local_indices) if local_indices else np.empty(0, dtype=np.int64)
    predictions = np.concatenate(local_values) if local_values else np.empty(0, dtype=np.float32)
    output = Path(args.output)
    parts_dir = output.parent / f"{output.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_path = parts_dir / f"rank_{rank:02d}.npz"
    np.savez_compressed(part_path, frame_index=indices, frame_value=predictions)

    if distributed:
        dist.barrier(device_ids=[local_rank])
    if rank != 0:
        dist.destroy_process_group()
        return

    values = np.full(total_frames, np.nan, dtype=np.float32)
    for part_rank in range(world_size):
        part = np.load(parts_dir / f"rank_{part_rank:02d}.npz")
        values[part["frame_index"]] = part["frame_value"]

    direct_model_frames = int(np.isfinite(values).sum())
    if args.frame_stride > 1:
        for episode in range(len(offsets_cpu) - 1):
            start, end = int(offsets_cpu[episode]), int(offsets_cpu[episode + 1])
            known = np.flatnonzero(np.isfinite(values[start:end]))
            if known.size:
                values[start:end] = np.interp(
                    np.arange(end - start), known, values[start:end][known]
                ).astype(np.float32)

    advantage = np.full_like(values, np.nan)
    offsets = labels["episode_offsets"]
    for episode in range(len(offsets) - 1):
        start, end = int(offsets[episode]), int(offsets[episode + 1])
        episode_values = values[start:end]
        for frame in range(len(episode_values)):
            available = min(args.advantage_horizon, len(episode_values) - frame - 1)
            if available <= 0 or not np.isfinite(episode_values[frame]):
                continue
            future = episode_values[frame + 1 : frame + available + 1]
            valid = np.isfinite(future)
            if valid.any():
                advantage[start + frame] = 5.0 * float(
                    np.mean(future[valid] - episode_values[frame])
                )

    advantage_label = np.zeros_like(values, dtype=np.int8)
    finite_advantage = np.isfinite(advantage)
    negative_threshold = None
    positive_threshold = None
    if finite_advantage.any():
        finite_values = advantage[finite_advantage]
        negative_threshold = float(np.quantile(finite_values, args.advantage_negative_quantile))
        positive_threshold = float(np.quantile(finite_values, args.advantage_positive_quantile))
        advantage_label[finite_advantage & (advantage <= negative_threshold)] = -1
        advantage_label[finite_advantage & (advantage >= positive_threshold)] = 1

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        frame_value=values,
        action_advantage=advantage,
        advantage_label=advantage_label,
    )
    summary = {
        "output": str(output),
        "labeled_frames": int(np.isfinite(values).sum()),
        "direct_model_frames": direct_model_frames,
        "interpolated_frames": int(np.isfinite(values).sum()) - direct_model_frames,
        "frame_stride": args.frame_stride,
        "total_frames": total_frames,
        "value_min": float(np.nanmin(values)),
        "value_max": float(np.nanmax(values)),
        "value_mean": float(np.nanmean(values)),
        "advantage_horizon": args.advantage_horizon,
        "advantage_negative_threshold": negative_threshold,
        "advantage_positive_threshold": positive_threshold,
        "advantage_label_counts": {
            "negative": int(np.count_nonzero(advantage_label == -1)),
            "neutral": int(np.count_nonzero(advantage_label == 0)),
            "positive": int(np.count_nonzero(advantage_label == 1)),
        },
        "world_size": world_size,
        "batches_per_rank": inference_batches,
        "parts_dir": str(parts_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
