#!/usr/bin/env python3
"""Train a JAX value head on frozen OpenPI/Pi0.5 features."""

from __future__ import annotations

import argparse
import copy
import functools
import json
import time
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from jax_value_adapter import (
    batch_to_next_observation,
    batch_to_observation,
    build_jax_model_config,
    import_openpi,
    jax_params_path,
    load_settings,
    make_value_loader,
    targets_from_batch,
)


def weighted_mse(prediction, target, sample_weight):
    squared_error = jnp.square(prediction - target)
    return jnp.sum(squared_error * sample_weight) / jnp.maximum(jnp.sum(sample_weight), 1.0)


def active_loss_weights(settings: dict, step: int) -> tuple[str, float, float]:
    progress_only_steps = int(settings.get("progress_only_steps", 0))
    if progress_only_steps > 0 and step <= progress_only_steps:
        return (
            "progress_only",
            float(settings.get("progress_only_td_weight", 0.0)),
            float(settings.get("progress_only_progress_weight", 1.0)),
        )
    return "progress_td", float(settings["td_weight"]), float(settings["progress_weight"])


def linear_value(head_params, features):
    return jnp.matmul(features, head_params["kernel"]) + head_params["bias"]


def init_head_params(rng, feature_dim: int):
    kernel_rng, _ = jax.random.split(rng)
    return {
        "kernel": jax.random.normal(kernel_rng, (feature_dim, 1), dtype=jnp.float32) * 0.02,
        "bias": jnp.zeros((1,), dtype=jnp.float32),
    }


def encode_value_features(openpi, model, observation):
    observation = openpi.model_lib.preprocess_observation(None, observation, train=False)
    batch = observation.state.shape[0]
    noise = jnp.zeros((batch, model.action_horizon, model.action_dim), dtype=jnp.float32)
    time = jnp.full((batch,), 0.5, dtype=jnp.float32)
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, noise, time)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = openpi.pi0.make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=attn_mask,
        positions=positions,
        adarms_cond=[None, adarms_cond],
    )
    return suffix_out[:, 0, :].astype(jnp.float32)


def make_apply_value(openpi, backbone_graphdef):
    def apply_value(backbone_state, head_params, observation):
        model = nnx.merge(backbone_graphdef, backbone_state)
        model.eval()
        features = encode_value_features(openpi, model, observation)
        return linear_value(head_params, features)

    return apply_value


def make_train_step(openpi, backbone_graphdef, tx, gamma: float):
    apply_value = make_apply_value(openpi, backbone_graphdef)

    @jax.jit
    def train_step(backbone_state, head_params, target_head_params, opt_state, current_obs, next_obs, targets, td_weight, progress_weight):
        def loss_fn(params):
            prediction = apply_value(backbone_state, params, current_obs)
            next_value = apply_value(backbone_state, target_head_params, next_obs)
            td_target = jnp.clip(targets["reward"] + gamma * (1.0 - targets["done"]) * next_value, -1.0, 1.0)
            td_loss = weighted_mse(prediction, td_target, targets["sample_weight"])
            progress_loss = weighted_mse(prediction, targets["progress"], targets["sample_weight"])
            return td_weight * td_loss + progress_weight * progress_loss, (td_loss, progress_loss)

        (loss, (td_loss, progress_loss)), grads = jax.value_and_grad(loss_fn, has_aux=True)(head_params)
        updates, new_opt_state = tx.update(grads, opt_state, head_params)
        new_head_params = optax.apply_updates(head_params, updates)
        return new_head_params, new_opt_state, {
            "loss": loss,
            "td_loss": td_loss,
            "progress_loss": progress_loss,
            "grad_norm": optax.global_norm(grads),
        }

    return train_step


def make_eval_step(openpi, backbone_graphdef, gamma: float):
    apply_value = make_apply_value(openpi, backbone_graphdef)

    @jax.jit
    def eval_step(backbone_state, head_params, target_head_params, current_obs, next_obs, targets, td_weight, progress_weight):
        prediction = apply_value(backbone_state, head_params, current_obs)
        next_value = apply_value(backbone_state, target_head_params, next_obs)
        td_target = jnp.clip(targets["reward"] + gamma * (1.0 - targets["done"]) * next_value, -1.0, 1.0)
        td_loss = weighted_mse(prediction, td_target, targets["sample_weight"])
        progress_loss = weighted_mse(prediction, targets["progress"], targets["sample_weight"])
        return {
            "loss": td_weight * td_loss + progress_weight * progress_loss,
            "td_loss": td_loss,
            "progress_loss": progress_loss,
        }

    return eval_step


def load_backbone(openpi, model_config, params_path: Path, rng):
    model = model_config.create(rng)
    model.eval()
    graphdef, state = nnx.split(model)
    params = openpi.model_lib.restore_params(params_path, restore_type=jax.Array, dtype=jnp.bfloat16)
    state.replace_by_pure_dict(params)
    return graphdef, state


def save_checkpoint(path: Path, head_params, target_head_params, opt_state, step: int, settings: dict, metrics: dict):
    path.mkdir(parents=True, exist_ok=True)
    state = {
        "head": jax.device_get(head_params),
        "target_head": jax.device_get(target_head_params),
        "opt_state": jax.device_get(opt_state),
        "step": np.asarray(step, dtype=np.int64),
    }
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path / "value_state", state)
    head_np = jax.device_get(head_params)
    np.savez_compressed(path / "value_head.npz", kernel=np.asarray(head_np["kernel"]), bias=np.asarray(head_np["bias"]))
    (path / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (path / "config.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate(loader, labels, openpi, backbone_state, head_params, target_head_params, eval_step, batches: int, td_weight: float, progress_weight: float):
    values = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= batches:
            break
        current_obs = batch_to_observation(openpi, batch)
        next_obs = batch_to_next_observation(openpi, batch)
        target_values, _ = targets_from_batch(labels, batch)
        metrics = eval_step(backbone_state, head_params, target_head_params, current_obs, next_obs, target_values, td_weight, progress_weight)
        values.append(jax.device_get(metrics))
    if not values:
        return {}
    return {
        key: float(np.mean([float(item[key]) for item in values]))
        for key in ("loss", "td_loss", "progress_loss")
    }


def self_test() -> None:
    rng = jax.random.key(0)
    features = jax.random.normal(rng, (4, 8))
    params = init_head_params(rng, 8)
    targets = {
        "reward": jnp.zeros((4, 1), dtype=jnp.float32),
        "done": jnp.zeros((4, 1), dtype=jnp.float32),
        "progress": jnp.linspace(0.0, 1.0, 4, dtype=jnp.float32)[:, None],
        "sample_weight": jnp.ones((4, 1), dtype=jnp.float32),
    }
    prediction = linear_value(params, features)
    loss = weighted_mse(prediction, targets["progress"], targets["sample_weight"])
    grads = jax.grad(lambda p: weighted_mse(linear_value(p, features), targets["progress"], targets["sample_weight"]))(params)
    tx = optax.adamw(1e-3, weight_decay=1e-4)
    updates, _ = tx.update(grads, tx.init(params), params)
    new_params = optax.apply_updates(params, updates)
    print(json.dumps({"self_test_loss": float(loss), "kernel_changed": bool(np.any(np.asarray(new_params["kernel"] != params["kernel"])))}, indent=2))


def check_data(args, settings, openpi, model_config) -> None:
    if args.batch_size:
        settings["batch_size"] = args.batch_size
    if args.num_workers is not None:
        settings["num_workers"] = args.num_workers
    loader, data_config = make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=False,
        num_batches=1,
        num_workers=int(settings.get("num_workers", 0)),
        drop_last=True,
        framework="numpy",
    )
    batch = next(iter(loader))
    labels = np.load(settings["labels_path"], mmap_mode="r")
    targets, flat = targets_from_batch(labels, batch)
    report = {
        "repo_id": data_config.repo_id,
        "asset_id": data_config.asset_id,
        "norm_stats_loaded": data_config.norm_stats is not None,
        "batch_size": int(np.asarray(batch["state"]).shape[0]),
        "state_shape": list(np.asarray(batch["state"]).shape),
        "next_state_shape": list(np.asarray(batch["next_state"]).shape),
        "action_shape": list(np.asarray(batch["actions"]).shape),
        "image_shape": list(np.asarray(batch["image"]["base_0_rgb"]).shape),
        "flat_index_min": int(flat.min()),
        "flat_index_max": int(flat.max()),
        "progress_mean": float(np.asarray(targets["progress"]).mean()),
        "sample_weight_mean": float(np.asarray(targets["sample_weight"]).mean()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--run-name", default="semantic_value_jax_v1")
    parser.add_argument("--progress-only-steps", type=int)
    parser.add_argument("--validation-interval", type=int)
    parser.add_argument("--validation-batches", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    settings = load_settings(args.config)
    if args.steps is not None:
        settings["train_steps"] = args.steps
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
    if args.num_workers is not None:
        settings["num_workers"] = args.num_workers
    if args.progress_only_steps is not None:
        settings["progress_only_steps"] = args.progress_only_steps
    if args.validation_interval is not None:
        settings["validation_interval"] = args.validation_interval
    if args.validation_batches is not None:
        settings["validation_batches"] = args.validation_batches
    if args.save_interval is not None:
        settings["save_interval"] = args.save_interval

    openpi = import_openpi(settings.get("openpi_root", "/home/user02/zyf/openpi"))
    model_config = build_jax_model_config(settings, openpi)

    if args.check_data:
        check_data(args, settings, openpi, model_config)
        return

    rng = jax.random.key(int(settings.get("seed", 42)))
    backbone_rng, head_rng = jax.random.split(rng)
    labels = np.load(settings["labels_path"], mmap_mode="r")
    params_path = jax_params_path(settings)
    backbone_graphdef, backbone_state = load_backbone(openpi, model_config, params_path, backbone_rng)

    train_loader, _ = make_value_loader(settings, openpi, model_config, shuffle=True, num_batches=None, drop_last=True)
    val_loader, _ = make_value_loader(
        settings,
        openpi,
        model_config,
        shuffle=False,
        num_batches=int(settings.get("validation_batches", 32)),
        drop_last=True,
    )

    first_batch = next(iter(make_value_loader(settings, openpi, model_config, shuffle=False, num_batches=1, drop_last=True)[0]))
    first_features = encode_value_features(openpi, nnx.merge(backbone_graphdef, backbone_state), batch_to_observation(openpi, first_batch))
    feature_dim = int(first_features.shape[-1])
    head_params = init_head_params(head_rng, feature_dim)
    target_head_params = copy.deepcopy(head_params)
    tx = optax.adamw(float(settings["learning_rate"]), weight_decay=float(settings.get("weight_decay", 0.0)))
    opt_state = tx.init(head_params)
    train_step = make_train_step(openpi, backbone_graphdef, tx, float(settings["gamma"]))
    eval_step = make_eval_step(openpi, backbone_graphdef, float(settings["gamma"]))

    run_dir = Path(settings.get("jax_output_root") or settings["output_root"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "train_metrics.jsonl"
    iterator = iter(train_loader)
    start_time = time.time()
    last_metrics = {}

    for step in range(1, int(settings["train_steps"]) + 1):
        stage, td_weight, progress_weight = active_loss_weights(settings, step)
        batch = next(iterator)
        current_obs = batch_to_observation(openpi, batch)
        next_obs = batch_to_next_observation(openpi, batch)
        target_values, _ = targets_from_batch(labels, batch)
        head_params, opt_state, metrics = train_step(
            backbone_state,
            head_params,
            target_head_params,
            opt_state,
            current_obs,
            next_obs,
            target_values,
            jnp.asarray(td_weight, dtype=jnp.float32),
            jnp.asarray(progress_weight, dtype=jnp.float32),
        )
        tau = float(settings.get("ema_tau", 0.01))
        target_head_params = jax.tree.map(lambda target, online: (1.0 - tau) * target + tau * online, target_head_params, head_params)

        if step == 1 or step % 25 == 0:
            metrics_np = jax.device_get(metrics)
            last_metrics = {
                "step": step,
                "stage": stage,
                "td_weight": td_weight,
                "progress_weight": progress_weight,
                "train_loss": float(metrics_np["loss"]),
                "train_td_loss": float(metrics_np["td_loss"]),
                "train_progress_loss": float(metrics_np["progress_loss"]),
                "grad_norm": float(metrics_np["grad_norm"]),
                "elapsed_s": time.time() - start_time,
                "feature_dim": feature_dim,
                "jax_devices": [str(device) for device in jax.devices()],
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_metrics) + "\n")
            print(json.dumps(last_metrics), flush=True)

        if int(settings.get("validation_interval", 0)) > 0 and step % int(settings["validation_interval"]) == 0:
            validation = evaluate(
                val_loader,
                labels,
                openpi,
                backbone_state,
                head_params,
                target_head_params,
                eval_step,
                int(settings.get("validation_batches", 32)),
                td_weight,
                progress_weight,
            )
            last_metrics.update({f"validation_{key}": value for key, value in validation.items()})
            last_metrics["step"] = step
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_metrics) + "\n")
            print(json.dumps(last_metrics), flush=True)

        if step % int(settings["save_interval"]) == 0 or step == int(settings["train_steps"]):
            save_checkpoint(
                run_dir / "checkpoints" / f"step_{step:08d}",
                head_params,
                target_head_params,
                opt_state,
                step,
                settings,
                last_metrics,
            )


if __name__ == "__main__":
    main()

