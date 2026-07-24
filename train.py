#!/usr/bin/env python3
"""Train a deterministic semantic progress-value head on frozen RISE features."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from rise_adapter import (
    encode_value_features,
    future_observation,
    import_rise,
    instantiate_eager_model,
    make_loader,
    move_observation,
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def flat_indices(labels, observation, device):
    episode = observation.episode_index.long().reshape(-1)
    frame = observation.frame_index.long().reshape(-1)
    offsets = torch.as_tensor(labels["episode_offsets"], device=device, dtype=torch.long)
    return offsets[episode] + frame


def targets(labels, observation, device):
    index = flat_indices(labels, observation, device).cpu().numpy()
    reward = torch.from_numpy(labels["reward"][index]).to(device=device, dtype=torch.float32).unsqueeze(1)
    done = torch.from_numpy(labels["done"][index]).to(device=device, dtype=torch.float32).unsqueeze(1)
    progress = torch.from_numpy(labels["progress"][index]).to(device=device, dtype=torch.float32).unsqueeze(1)
    if "sample_weight" in labels.files:
        sample_weight = torch.from_numpy(labels["sample_weight"][index]).to(
            device=device,
            dtype=torch.float32,
        ).unsqueeze(1)
    else:
        sample_weight = torch.ones_like(reward)
    return reward, done, progress, sample_weight


def weighted_mse(prediction, target, sample_weight):
    squared_error = (prediction - target).pow(2)
    return (squared_error * sample_weight).sum() / sample_weight.sum().clamp_min(1.0)


def active_loss_weights(settings, step: int):
    progress_only_steps = int(settings.get("progress_only_steps", 0))
    if progress_only_steps > 0 and step <= progress_only_steps:
        return (
            "progress_only",
            float(settings.get("progress_only_td_weight", 0.0)),
            float(settings.get("progress_only_progress_weight", 1.0)),
        )
    return "progress_td", float(settings["td_weight"]), float(settings["progress_weight"])


@torch.no_grad()
def evaluate(
    model,
    online_head,
    target_head,
    loader,
    labels,
    rise,
    settings,
    device,
    batches,
    td_weight,
    progress_weight,
):
    model.eval()
    online_head.eval()
    losses, td_losses, progress_losses = [], [], []
    iterator = iter(loader)
    for _ in range(batches):
        observation, _ = next(iterator)
        observation = move_observation(observation, device)
        next_observation = future_observation(observation, rise.Observation)
        reward, done, progress, sample_weight = targets(labels, observation, device)
        current_features = encode_value_features(
            model, observation, make_att_2d_masks=rise.make_att_2d_masks
        )
        next_features = encode_value_features(
            model, next_observation, make_att_2d_masks=rise.make_att_2d_masks
        )
        prediction = online_head(current_features)
        next_value = target_head(next_features)
        td_target = torch.clamp(
            reward + float(settings["gamma"]) * (1.0 - done) * next_value,
            -1.0,
            1.0,
        )
        td_loss = weighted_mse(prediction, td_target, sample_weight)
        progress_loss = weighted_mse(prediction, progress, sample_weight)
        loss = td_weight * td_loss + progress_weight * progress_loss
        losses.append(float(loss))
        td_losses.append(float(td_loss))
        progress_losses.append(float(progress_loss))
    return {
        "loss": float(np.mean(losses)),
        "td_loss": float(np.mean(td_losses)),
        "progress_loss": float(np.mean(progress_losses)),
    }


def save_checkpoint(path: Path, online_head, target_head, optimizer, step, settings, metrics):
    path.mkdir(parents=True, exist_ok=True)
    head = online_head.module if isinstance(online_head, DistributedDataParallel) else online_head
    safetensors.torch.save_model(head, path / "value_head.safetensors")
    safetensors.torch.save_model(target_head, path / "target_value_head.safetensors")
    torch.save({"optimizer": optimizer.state_dict(), "step": step}, path / "trainer_state.pt")
    (path / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--run-name", default="semantic_value_v1")
    parser.add_argument("--progress-only-steps", type=int)
    args = parser.parse_args()
    settings = load_json(Path(args.config))
    if args.steps is not None:
        settings["train_steps"] = args.steps
    if args.device is not None:
        settings["device"] = args.device
    if args.progress_only_steps is not None:
        settings["progress_only_steps"] = args.progress_only_steps

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    seed = int(settings["seed"]) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(f"cuda:{local_rank}" if world_size > 1 else settings["device"])
    torch.cuda.set_device(device)

    labels = np.load(settings["labels_path"], mmap_mode="r")
    train_loader, train_config = make_loader(settings, split="train_tasks", shuffle=True)
    val_loader, _ = make_loader(
        settings,
        split="val_tasks",
        shuffle=False,
        num_batches=int(settings["validation_batches"]),
    )
    rise = import_rise(settings["rise_root"])
    from openpi_value.models.model import Observation

    rise.Observation = Observation
    model = instantiate_eager_model(rise.PI0Pytorch, train_config.model)
    checkpoint = Path(settings["base_checkpoint"])
    checkpoint_file = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    safetensors.torch.load_model(model, checkpoint_file, strict=False)
    model.to(device=device, dtype=torch.bfloat16)
    model.value_head.float()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.value_head.parameters():
        parameter.requires_grad = True
    model.value_head.train()

    online_head = model.value_head
    if world_size > 1:
        online_head = DistributedDataParallel(
            online_head,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )
    target_head = copy.deepcopy(model.value_head).to(device).eval()
    for parameter in target_head.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(
        online_head.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )

    run_dir = Path(settings["output_root"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "train_metrics.jsonl"
    iterator = iter(train_loader)
    start_time = time.time()
    last_metrics = {}

    for step in range(1, int(settings["train_steps"]) + 1):
        stage, td_weight, progress_weight = active_loss_weights(settings, step)
        observation, _ = next(iterator)
        observation = move_observation(observation, device)
        next_observation = future_observation(observation, rise.Observation)
        reward, done, progress, sample_weight = targets(labels, observation, device)

        current_features = encode_value_features(
            model, observation, make_att_2d_masks=rise.make_att_2d_masks
        )
        next_features = encode_value_features(
            model, next_observation, make_att_2d_masks=rise.make_att_2d_masks
        )
        prediction = online_head(current_features)
        with torch.no_grad():
            next_value = target_head(next_features)
            td_target = torch.clamp(
                reward + float(settings["gamma"]) * (1.0 - done) * next_value,
                -1.0,
                1.0,
        )
        td_loss = weighted_mse(prediction, td_target, sample_weight)
        progress_loss = weighted_mse(prediction, progress, sample_weight)
        loss = td_weight * td_loss + progress_weight * progress_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(online_head.parameters(), 1.0)
        optimizer.step()

        tau = float(settings["ema_tau"])
        with torch.no_grad():
            source_head = online_head.module if isinstance(online_head, DistributedDataParallel) else online_head
            for online, target in zip(source_head.parameters(), target_head.parameters(), strict=True):
                target.mul_(1.0 - tau).add_(online, alpha=tau)

        if rank == 0 and (step == 1 or step % 25 == 0):
            last_metrics = {
                "step": step,
                "stage": stage,
                "td_weight": td_weight,
                "progress_weight": progress_weight,
                "train_loss": float(loss.detach()),
                "train_td_loss": float(td_loss.detach()),
                "train_progress_loss": float(progress_loss.detach()),
                "grad_norm": float(grad_norm),
                "elapsed_s": time.time() - start_time,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_metrics) + "\n")
            print(json.dumps(last_metrics), flush=True)

        if step % int(settings["validation_interval"]) == 0:
            validation = evaluate(
                model,
                online_head,
                target_head,
                val_loader,
                labels,
                rise,
                settings,
                device,
                int(settings["validation_batches"]),
                td_weight,
                progress_weight,
            )
            if rank == 0:
                last_metrics.update({f"validation_{key}": value for key, value in validation.items()})
                last_metrics["step"] = step
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(last_metrics) + "\n")
                print(json.dumps(last_metrics), flush=True)
            online_head.train()
            if world_size > 1:
                dist.barrier()

        if rank == 0 and (
            step % int(settings["save_interval"]) == 0 or step == int(settings["train_steps"])
        ):
            save_checkpoint(
                run_dir / "checkpoints" / f"step_{step:08d}",
                online_head,
                target_head,
                optimizer,
                step,
                settings,
                last_metrics,
            )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
