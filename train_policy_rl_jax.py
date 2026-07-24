#!/usr/bin/env python3
"""Value-guided JAX policy fine-tuning for Kuavo PI0.5.

This is an offline RL/AWR-style update: the frozen value model is used before
this script to write per-frame advantages, then PI0.5 is fine-tuned with a
weighted behavior-cloning loss.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_value_adapter import (
    batch_to_observation,
    build_jax_model_config,
    flat_indices,
    import_openpi,
    jax_assets_dir,
    jax_params_path,
    load_settings,
    make_value_loader,
)


class DataConfigHandle:
    def __init__(self, data_config):
        self._data_config = data_config

    def data_config(self):
        return self._data_config


@dataclasses.dataclass(frozen=True)
class TrainablePathFilter:
    mode: str

    def __call__(self, path, value) -> bool:
        del value
        if self.mode == "all":
            return True
        joined = "/".join(str(part) for part in path)
        action_head = (
            joined.startswith("action_in_proj/")
            or joined.startswith("action_out_proj/")
            or joined.startswith("time_mlp_in/")
            or joined.startswith("time_mlp_out/")
        )
        if self.mode == "action_head":
            return action_head
        if self.mode == "action_expert":
            return action_head or ("PaliGemma/llm/" in joined and "_1" in joined)
        raise ValueError(f"Unknown trainable mode: {self.mode}")


def make_trainable_filter(mode: str):
    if mode not in {"action_head", "action_expert", "all"}:
        raise ValueError("--trainable must be one of: action_head, action_expert, all")
    return nnx.All(nnx.Param, TrainablePathFilter(mode))


def tree_leaf_count(tree) -> int:
    leaves = jax.tree_util.tree_leaves(tree)
    return int(sum(np.prod(getattr(leaf, "shape", ())) for leaf in leaves if hasattr(leaf, "shape")))


def load_policy_weights(
    predictions_path: str | Path,
    *,
    key: str,
    mode: str,
    beta: float,
    min_weight: float,
    max_weight: float,
    center: str,
    normalize_mean: bool,
    positive_label_weight: float,
    neutral_label_weight: float,
    negative_label_weight: float,
    nan_weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    predictions = np.load(predictions_path, mmap_mode="r")
    if mode == "label":
        if "advantage_label" not in predictions.files:
            raise KeyError("weight mode 'label' requires 'advantage_label' in predictions")
        label = np.asarray(predictions["advantage_label"], dtype=np.int8)
        weights = np.full(label.shape, neutral_label_weight, dtype=np.float32)
        weights[label > 0] = positive_label_weight
        weights[label < 0] = negative_label_weight
        source = label.astype(np.float32)
    else:
        if key not in predictions.files:
            raise KeyError(f"{key!r} not found in predictions file")
        source = np.asarray(predictions[key], dtype=np.float32)
        finite = np.isfinite(source)
        clean = np.nan_to_num(source, nan=0.0, posinf=0.0, neginf=0.0)
        if center == "mean" and finite.any():
            clean = clean - float(source[finite].mean())
        elif center == "median" and finite.any():
            clean = clean - float(np.median(source[finite]))
        elif center != "none":
            raise ValueError("--advantage-center must be one of: none, mean, median")

        if mode == "exp":
            scaled = np.clip(clean / beta, -20.0, 20.0)
            weights = np.exp(scaled).astype(np.float32)
        elif mode == "linear":
            weights = (1.0 + clean / beta).astype(np.float32)
        else:
            raise ValueError("--weight-mode must be one of: exp, linear, label")
        weights[~finite] = nan_weight

    weights = np.clip(weights, min_weight, max_weight).astype(np.float32)
    finite_weights = np.isfinite(weights)
    if normalize_mean and finite_weights.any():
        mean = float(weights[finite_weights].mean())
        if mean > 0:
            weights = weights / mean
            weights = np.clip(weights, min_weight, max_weight).astype(np.float32)

    finite_source = np.isfinite(source)
    summary = {
        "predictions_path": str(predictions_path),
        "source_key": "advantage_label" if mode == "label" else key,
        "weight_mode": mode,
        "frames": int(weights.shape[0]),
        "source_finite_fraction": float(finite_source.mean()) if source.size else 0.0,
        "source_min": float(np.nanmin(source)) if finite_source.any() else None,
        "source_max": float(np.nanmax(source)) if finite_source.any() else None,
        "source_mean": float(np.nanmean(source)) if finite_source.any() else None,
        "weight_min": float(np.nanmin(weights)),
        "weight_max": float(np.nanmax(weights)),
        "weight_mean": float(np.nanmean(weights)),
    }
    return weights, summary


def batch_weights(labels, predictions_weights: np.ndarray, batch: dict[str, Any], *, use_label_sample_weight: bool) -> tuple[jnp.ndarray, np.ndarray]:
    index = flat_indices(labels, batch)
    weights = predictions_weights[index].astype(np.float32, copy=True)
    if use_label_sample_weight and "sample_weight" in labels.files:
        weights *= np.asarray(labels["sample_weight"][index], dtype=np.float32)
    weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    return jnp.asarray(weights, dtype=jnp.float32), index


def make_lr_schedule(args):
    decay_steps = max(args.steps, args.warmup_steps + 1)
    return optax.warmup_cosine_decay_schedule(
        init_value=args.learning_rate / max(args.warmup_steps + 1, 1),
        peak_value=args.learning_rate,
        warmup_steps=args.warmup_steps,
        decay_steps=decay_steps,
        end_value=args.min_learning_rate,
    )


def init_train_state(openpi, model_config, params_path: Path, trainable_filter, tx, rng, ema_decay: float | None):
    from openpi.training import utils as training_utils

    model = model_config.create(rng)
    graphdef, state = nnx.split(model)
    loaded = openpi.model_lib.restore_params(params_path, restore_type=jax.Array)
    state.replace_by_pure_dict(loaded)
    return training_utils.TrainState(
        step=jnp.asarray(0, dtype=jnp.int32),
        params=state,
        model_def=graphdef,
        tx=tx,
        opt_state=tx.init(state.filter(trainable_filter)),
        ema_decay=ema_decay,
        ema_params=None if ema_decay is None else state,
    )


def make_train_step(trainable_filter):
    @jax.jit
    def train_step(rng, state, observation, actions, weights):
        model = nnx.merge(state.model_def, state.params)
        model.train()

        def loss_fn(model, step_rng, obs, act, sample_weights):
            chunked_loss = model.compute_loss(step_rng, obs, act, train=True)
            per_sample_loss = jnp.mean(chunked_loss, axis=-1)
            sample_weights = sample_weights.reshape(per_sample_loss.shape)
            denom = jnp.maximum(jnp.sum(sample_weights), 1e-6)
            loss = jnp.sum(per_sample_loss * sample_weights) / denom
            return loss, {
                "unweighted_action_loss": jnp.mean(per_sample_loss),
                "weight_mean": jnp.mean(sample_weights),
                "weight_min": jnp.min(sample_weights),
                "weight_max": jnp.max(sample_weights),
            }

        train_rng = jax.random.fold_in(rng, state.step)
        diff_state = nnx.DiffState(0, trainable_filter)
        (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
            model,
            train_rng,
            observation,
            actions,
            weights,
        )
        params = state.params.filter(trainable_filter)
        updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        nnx.update(model, new_params)
        full_params = nnx.state(model)
        new_state = dataclasses.replace(state, step=state.step + 1, params=full_params, opt_state=new_opt_state)
        if state.ema_decay is not None:
            new_state = dataclasses.replace(
                new_state,
                ema_params=jax.tree.map(
                    lambda old, new: state.ema_decay * old + (1.0 - state.ema_decay) * new,
                    state.ema_params,
                    full_params,
                ),
            )
        aux = {**aux, "loss": loss, "grad_norm": optax.global_norm(grads)}
        return new_state, aux

    return train_step


def make_eval_step(trainable_filter):
    del trainable_filter

    @jax.jit
    def eval_step(rng, state, observation, actions, weights):
        model = nnx.merge(state.model_def, state.params)
        model.eval()
        chunked_loss = model.compute_loss(rng, observation, actions, train=False)
        per_sample_loss = jnp.mean(chunked_loss, axis=-1)
        weights = weights.reshape(per_sample_loss.shape)
        loss = jnp.sum(per_sample_loss * weights) / jnp.maximum(jnp.sum(weights), 1e-6)
        return {
            "loss": loss,
            "unweighted_action_loss": jnp.mean(per_sample_loss),
            "weight_mean": jnp.mean(weights),
        }

    return eval_step


def evaluate(loader, labels, policy_weights, openpi, state, eval_step, rng, batches: int, use_label_sample_weight: bool):
    metrics = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= batches:
            break
        observation = batch_to_observation(openpi, batch)
        weights, _ = batch_weights(labels, policy_weights, batch, use_label_sample_weight=use_label_sample_weight)
        batch_metrics = eval_step(jax.random.fold_in(rng, batch_index), state, observation, batch["actions"], weights)
        metrics.append(jax.device_get(batch_metrics))
    if not metrics:
        return {}
    return {key: float(np.mean([float(item[key]) for item in metrics])) for key in metrics[0]}


def write_run_config(run_dir: Path, args, settings: dict[str, Any], weight_summary: dict[str, Any], trainable_count: int):
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "settings": settings,
        "weight_summary": weight_summary,
        "trainable_parameter_count": trainable_count,
        "base_params": str(jax_params_path(settings)),
        "assets_dir": str(jax_assets_dir(settings)),
    }
    (run_dir / "policy_rl_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def self_test():
    advantages = np.array([-0.2, 0.0, 0.2, np.nan], dtype=np.float32)
    path = Path("/tmp/policy_rl_self_test_predictions.npz")
    np.savez_compressed(path, action_advantage=advantages)
    weights, summary = load_policy_weights(
        path,
        key="action_advantage",
        mode="exp",
        beta=0.2,
        min_weight=0.1,
        max_weight=5.0,
        center="none",
        normalize_mean=True,
        positive_label_weight=2.0,
        neutral_label_weight=1.0,
        negative_label_weight=0.1,
        nan_weight=1.0,
    )
    print(json.dumps({"weights": weights.tolist(), "summary": summary}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--predictions", required=False, help="NPZ from infer_values_jax.py containing action_advantage.")
    parser.add_argument("--output-root", default="/mnt/data/kuavo/checkpoints/pi05_kuavo_value_rl")
    parser.add_argument("--run-name", default="pi05_value_rl_jax_v1")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=1e-10)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--trainable", choices=["action_head", "action_expert", "all"], default="action_expert")
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--weight-mode", choices=["exp", "linear", "label"], default="exp")
    parser.add_argument("--advantage-key", default="action_advantage")
    parser.add_argument("--advantage-beta", type=float, default=0.2)
    parser.add_argument("--advantage-center", choices=["none", "mean", "median"], default="none")
    parser.add_argument("--min-policy-weight", type=float, default=0.1)
    parser.add_argument("--max-policy-weight", type=float, default=5.0)
    parser.add_argument("--no-normalize-policy-weight", action="store_true")
    parser.add_argument("--nan-policy-weight", type=float, default=1.0)
    parser.add_argument("--positive-label-weight", type=float, default=2.0)
    parser.add_argument("--neutral-label-weight", type=float, default=1.0)
    parser.add_argument("--negative-label-weight", type=float, default=0.1)
    parser.add_argument("--use-label-sample-weight", action="store_true")
    parser.add_argument("--validation-interval", type=int, default=250)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--keep-period", type=int, default=1000)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.predictions:
        raise ValueError("--predictions is required unless --self-test is used")

    settings = load_settings(args.config)
    settings["batch_size"] = args.batch_size
    settings["num_workers"] = args.num_workers
    if args.seed is not None:
        settings["seed"] = args.seed

    labels = np.load(settings["labels_path"], mmap_mode="r")
    policy_weights, weight_summary = load_policy_weights(
        args.predictions,
        key=args.advantage_key,
        mode=args.weight_mode,
        beta=args.advantage_beta,
        min_weight=args.min_policy_weight,
        max_weight=args.max_policy_weight,
        center=args.advantage_center,
        normalize_mean=not args.no_normalize_policy_weight,
        positive_label_weight=args.positive_label_weight,
        neutral_label_weight=args.neutral_label_weight,
        negative_label_weight=args.negative_label_weight,
        nan_weight=args.nan_policy_weight,
    )
    total_frames = int(labels["episode_offsets"][-1])
    if len(policy_weights) != total_frames:
        raise ValueError(f"predictions length {len(policy_weights)} does not match labels total frames {total_frames}")

    openpi = import_openpi(settings.get("openpi_root", "/home/user02/zyf/openpi"))
    model_config = build_jax_model_config(settings, openpi)
    train_loader, data_config = make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=True,
        num_batches=None,
        num_workers=args.num_workers,
        drop_last=True,
        framework="jax",
        include_next=False,
    )
    val_loader, _ = make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=False,
        num_batches=args.validation_batches,
        num_workers=args.num_workers,
        drop_last=True,
        framework="jax",
        include_next=False,
    )

    first_batch = next(iter(make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=False,
        num_batches=1,
        num_workers=0,
        drop_last=True,
        framework="numpy",
        include_next=False,
    )[0]))
    first_weights, first_indices = batch_weights(labels, policy_weights, first_batch, use_label_sample_weight=args.use_label_sample_weight)
    if args.check_data:
        report = {
            "repo_id": data_config.repo_id,
            "asset_id": data_config.asset_id,
            "batch_size": int(np.asarray(first_batch["state"]).shape[0]),
            "state_shape": list(np.asarray(first_batch["state"]).shape),
            "action_shape": list(np.asarray(first_batch["actions"]).shape),
            "image_shape": list(np.asarray(first_batch["image"]["base_0_rgb"]).shape),
            "flat_index_min": int(first_indices.min()),
            "flat_index_max": int(first_indices.max()),
            "first_batch_weight_min": float(np.asarray(first_weights).min()),
            "first_batch_weight_max": float(np.asarray(first_weights).max()),
            "first_batch_weight_mean": float(np.asarray(first_weights).mean()),
            "weight_summary": weight_summary,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    from openpi.training import checkpoints as openpi_checkpoints

    trainable_filter = make_trainable_filter(args.trainable)
    tx = optax.chain(
        optax.clip_by_global_norm(args.clip_grad_norm),
        optax.adamw(make_lr_schedule(args), weight_decay=args.weight_decay),
    )
    rng = jax.random.key(int(settings.get("seed", 42)))
    init_rng, train_rng, eval_rng = jax.random.split(rng, 3)
    state = init_train_state(openpi, model_config, jax_params_path(settings), trainable_filter, tx, init_rng, args.ema_decay)
    trainable_count = tree_leaf_count(state.params.filter(trainable_filter))

    run_dir = Path(args.output_root) / args.run_name
    checkpoint_manager, _ = openpi_checkpoints.initialize_checkpoint_dir(
        run_dir,
        keep_period=args.keep_period,
        overwrite=args.overwrite,
        resume=False,
    )
    write_run_config(run_dir, args, settings, weight_summary, trainable_count)

    train_step = make_train_step(trainable_filter)
    eval_step = make_eval_step(trainable_filter)
    data_handle = DataConfigHandle(data_config)
    metrics_path = run_dir / "train_metrics.jsonl"
    iterator = iter(train_loader)
    start = time.time()
    last_metrics = {}

    for step in range(1, args.steps + 1):
        batch = next(iterator)
        observation = batch_to_observation(openpi, batch)
        weights, _ = batch_weights(labels, policy_weights, batch, use_label_sample_weight=args.use_label_sample_weight)
        state, metrics = train_step(train_rng, state, observation, batch["actions"], weights)
        if step == 1 or step % 25 == 0:
            metrics_np = jax.device_get(metrics)
            last_metrics = {
                "step": step,
                "loss": float(metrics_np["loss"]),
                "unweighted_action_loss": float(metrics_np["unweighted_action_loss"]),
                "grad_norm": float(metrics_np["grad_norm"]),
                "weight_mean": float(metrics_np["weight_mean"]),
                "weight_min": float(metrics_np["weight_min"]),
                "weight_max": float(metrics_np["weight_max"]),
                "elapsed_s": time.time() - start,
                "trainable": args.trainable,
                "trainable_parameter_count": trainable_count,
                "jax_devices": [str(device) for device in jax.devices()],
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_metrics) + "\n")
            print(json.dumps(last_metrics), flush=True)

        if args.validation_interval > 0 and step % args.validation_interval == 0:
            validation = evaluate(
                val_loader,
                labels,
                policy_weights,
                openpi,
                state,
                eval_step,
                eval_rng,
                args.validation_batches,
                args.use_label_sample_weight,
            )
            last_metrics.update({f"validation_{key}": value for key, value in validation.items()})
            last_metrics["step"] = step
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_metrics) + "\n")
            print(json.dumps(last_metrics), flush=True)

        if step % args.save_interval == 0 or step == args.steps:
            openpi_checkpoints.save_state(checkpoint_manager, state, data_handle, step)
            checkpoint_manager.wait_until_finished()
            (run_dir / f"latest_step_{step:08d}.json").write_text(
                json.dumps(last_metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main()
