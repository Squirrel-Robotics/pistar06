#!/usr/bin/env python3
"""Generate frame values and action advantages with the JAX value head."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from jax_value_adapter import (
    batch_to_observation,
    build_jax_model_config,
    flat_indices,
    import_openpi,
    jax_params_path,
    load_settings,
    make_value_loader,
)
from train_jax import encode_value_features, linear_value, load_backbone


def load_head(checkpoint: str | Path):
    checkpoint = Path(checkpoint)
    npz_path = checkpoint / "value_head.npz"
    if npz_path.exists():
        data = np.load(npz_path)
        return {
            "kernel": jnp.asarray(data["kernel"], dtype=jnp.float32),
            "bias": jnp.asarray(data["bias"], dtype=jnp.float32),
        }
    with ocp.PyTreeCheckpointer() as checkpointer:
        state = checkpointer.restore(checkpoint / "value_state")
    return {
        "kernel": jnp.asarray(state["head"]["kernel"], dtype=jnp.float32),
        "bias": jnp.asarray(state["head"]["bias"], dtype=jnp.float32),
    }


def filter_batch(batch, keep: np.ndarray):
    keep = np.asarray(keep, dtype=bool)
    batch_size = keep.shape[0]

    def maybe_filter(value):
        array = np.asarray(jax.device_get(value))
        if array.shape[:1] == (batch_size,):
            return jnp.asarray(array[keep])
        return value

    return jax.tree.map(maybe_filter, batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--advantage-horizon", type=int, default=50)
    parser.add_argument("--advantage-negative-quantile", type=float, default=0.20)
    parser.add_argument("--advantage-positive-quantile", type=float, default=0.70)
    args = parser.parse_args()

    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be at least 1")
    if args.advantage_horizon < 1:
        raise ValueError("--advantage-horizon must be at least 1")

    settings = load_settings(args.config)
    if args.batch_size:
        settings["batch_size"] = args.batch_size
    if args.num_workers is not None:
        settings["num_workers"] = args.num_workers

    labels = np.load(settings["labels_path"], mmap_mode="r")
    total_frames = int(labels["episode_offsets"][-1])
    batch_size = int(settings["batch_size"])
    full_epoch_batches = math.ceil(total_frames / batch_size)
    inference_batches = args.max_batches or full_epoch_batches

    openpi = import_openpi(settings.get("openpi_root", "/home/user02/zyf/openpi"))
    model_config = build_jax_model_config(settings, openpi)
    backbone_graphdef, backbone_state = load_backbone(openpi, model_config, jax_params_path(settings), jax.random.key(int(settings.get("seed", 42))))
    model = nnx.merge(backbone_graphdef, backbone_state)
    model.eval()
    head_params = load_head(args.checkpoint)

    loader, _ = make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=False,
        num_batches=inference_batches,
        drop_last=False,
    )

    local_indices = []
    local_values = []
    reward_cpu = labels["reward"]
    offsets_cpu = labels["episode_offsets"]
    episode_lengths = labels["episode_lengths"]

    @jax.jit
    def predict(obs):
        return linear_value(head_params, encode_value_features(openpi, model, obs)).squeeze(1)

    for batch_index, batch in enumerate(loader):
        episode_cpu = np.asarray(jax.device_get(batch["episode_index"]), dtype=np.int64).reshape(-1)
        frame_cpu = np.asarray(jax.device_get(batch["frame_index"]), dtype=np.int64).reshape(-1)
        flat_cpu = offsets_cpu[episode_cpu] + frame_cpu
        if args.frame_stride > 1:
            length_cpu = episode_lengths[episode_cpu]
            keep = (
                (frame_cpu % args.frame_stride == 0)
                | (frame_cpu == 0)
                | (frame_cpu == length_cpu - 1)
                | (reward_cpu[flat_cpu] != 0)
            )
            batch = filter_batch(batch, keep)
            flat_cpu = flat_cpu[keep]
            if flat_cpu.size == 0:
                continue
        obs = batch_to_observation(openpi, batch)
        prediction = np.asarray(jax.device_get(predict(obs)), dtype=np.float32)
        local_indices.append(flat_cpu.astype(np.int64, copy=False))
        local_values.append(prediction)
        if batch_index % 100 == 0:
            print(json.dumps({"batch": batch_index, "batches": inference_batches, "predictions": int(sum(len(x) for x in local_indices))}), flush=True)

    indices = np.concatenate(local_indices) if local_indices else np.empty(0, dtype=np.int64)
    predictions = np.concatenate(local_values) if local_values else np.empty(0, dtype=np.float32)
    values = np.full(total_frames, np.nan, dtype=np.float32)
    values[indices] = predictions

    direct_model_frames = int(np.isfinite(values).sum())
    if args.frame_stride > 1:
        for episode in range(len(offsets_cpu) - 1):
            start, end = int(offsets_cpu[episode]), int(offsets_cpu[episode + 1])
            known = np.flatnonzero(np.isfinite(values[start:end]))
            if known.size:
                values[start:end] = np.interp(np.arange(end - start), known, values[start:end][known]).astype(np.float32)

    advantage = np.full_like(values, np.nan)
    for episode in range(len(offsets_cpu) - 1):
        start, end = int(offsets_cpu[episode]), int(offsets_cpu[episode + 1])
        episode_values = values[start:end]
        for frame in range(len(episode_values)):
            available = min(args.advantage_horizon, len(episode_values) - frame - 1)
            if available <= 0 or not np.isfinite(episode_values[frame]):
                continue
            future = episode_values[frame + 1 : frame + available + 1]
            valid = np.isfinite(future)
            if valid.any():
                advantage[start + frame] = 5.0 * float(np.mean(future[valid] - episode_values[frame]))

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

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, frame_value=values, action_advantage=advantage, advantage_label=advantage_label)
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
        "batches": inference_batches,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
