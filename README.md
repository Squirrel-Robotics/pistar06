# Kuavo semantic progress value model

This project trains a deterministic progress-value head on frozen RISE
Pi0.5/PaliGemma features without modifying the upstream RISE checkout.

## Data contract

- LeRobot observations: three cameras, state, action, task, frame and episode IDs.
- Reviewed point rewards: `reward_assignments_training_ready.jsonl`.
- Reviewed negative intervals: `negative_reward_spans.jsonl`.
- Positive rewards are placed on the nearest timestamped frame.
- Complete negative rewards are distributed over the annotated behavior interval
  while preserving the total mapped event reward.
- The final configured frames receive a terminal success target because the
  current source dataset contains passed episodes.

Prepared labels are stored in a sidecar NPZ. Original parquet and video files
are never rewritten.

## Run

```bash
cd /home/user02/zyf/value_model
/home/user02/miniconda3/envs/openpi/bin/python prepare_labels.py

# Smoke test on physical GPU 1, remapped to cuda:0 in the process.
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1 \
  /home/user02/miniconda3/envs/openpi/bin/python train.py \
  --device cuda:0 --steps 10 --run-name smoke

# Seven-GPU training (physical GPUs 1-7; GPU 0 is left untouched).
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
  /home/user02/miniconda3/envs/openpi/bin/torchrun \
  --standalone --nnodes=1 --nproc_per_node=7 train.py \
  --steps 1000 --run-name semantic_value_v1_1000step
```

## JAX Training

The JAX path uses the OpenPI checkpoint configured in `jax_base_checkpoint`.
For the current setup this is:

```text
/mnt/data/kuavo/checkpoints/pi05_kuavo_eef_delta_dexhand_three_object_jax/kuavo_three_object_437eps_delta_eef_full_dexhand_10hz_h50_bs128_30k_20260718/6000
```

Quick checks:

```bash
cd /home/user02/zyf/value_model
PYTHONPATH=/home/user02/zyf/value_model \
  /home/user02/miniconda3/envs/openpi/bin/python train_jax.py --self-test

PYTHONPATH=/home/user02/zyf/value_model \
  /home/user02/miniconda3/envs/openpi/bin/python train_jax.py \
  --check-data --batch-size 2 --num-workers 0
```

One-GPU JAX smoke run:

```bash
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1 \
  /home/user02/miniconda3/envs/openpi/bin/python train_jax.py \
  --steps 1 --batch-size 1 --num-workers 0 \
  --validation-interval 0 --run-name jax_smoke
```

Recommended two-stage training:

```bash
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1 \
  /home/user02/miniconda3/envs/openpi/bin/python train_jax.py \
  --progress-only-steps 2000 --run-name semantic_value_jax_v1
```

JAX value-head checkpoints are written to:

```text
/home/user02/zyf/value_model/outputs_jax/<run-name>/checkpoints/step_XXXXXXXX/
```

Each checkpoint contains an Orbax `value_state/` tree plus an easy-to-load
`value_head.npz`.

## Inference

```bash
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
  /home/user02/miniconda3/envs/openpi/bin/torchrun \
  --standalone --nnodes=1 --nproc_per_node=7 infer_values.py \
  --checkpoint outputs/semantic_value_v1_1000step/checkpoints/step_00001000 \
  --batch-size 448 --frame-stride 5 \
  --output outputs/semantic_value_v1_1000step/frame_values_and_advantages.npz
```

The inference output contains `frame_value` and the RISE-style
`action_advantage = 5 * mean(V_future - V_now)` for every source frame. Rank
partials are retained beside it so the merge is auditable and recoverable.
With `--frame-stride 5`, every fifth frame plus all reward and episode boundary
frames are evaluated directly; remaining 30 Hz frame values are interpolated
within their episode. The output summary records both counts.

JAX inference uses the same output schema:

```bash
PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=1 \
  /home/user02/miniconda3/envs/openpi/bin/python infer_values_jax.py \
  --checkpoint outputs_jax/semantic_value_jax_v1/checkpoints/step_00010000 \
  --batch-size 16 --frame-stride 5 \
  --output outputs_jax/semantic_value_jax_v1/frame_values_and_advantages.npz
```

## JAX Policy RL Fine-Tuning

After `infer_values_jax.py` has produced `frame_values_and_advantages.npz`,
fine-tune PI0.5 with value-guided weighted behavior cloning:

```bash
cd /home/user02/zyf/value_model

PYTHONPATH=/home/user02/zyf/value_model CUDA_VISIBLE_DEVICES=5 \
  /home/user02/miniconda3/envs/openpi/bin/python train_policy_rl_jax.py \
  --predictions outputs_jax/semantic_value_jax_v1_10k_20260724_gpu4/frame_values_and_advantages.npz \
  --run-name pi05_value_rl_jax_v1 \
  --steps 5000 \
  --batch-size 1 \
  --trainable action_expert
```

The default objective is AWR-style:

```text
loss = sum(exp(action_advantage / beta) * pi05_action_loss) / sum(weight)
```

with clipped, mean-normalized weights. The default `--trainable action_expert`
updates the PI0.5 action expert and action projection layers. Use
`--trainable action_head` for a very small smoke run, or `--trainable all` only
when there is enough memory/FSDP coverage.

Policy checkpoints are saved in OpenPI format under:

```text
/mnt/data/kuavo/checkpoints/pi05_kuavo_value_rl/<run-name>/<step>/
```

```bash
/home/user02/miniconda3/envs/openpi/bin/python evaluate_values.py \
  --labels labels/reward_labels.npz \
  --predictions outputs/semantic_value_v1_best750/frame_values_and_advantages.npz \
  --output outputs/semantic_value_v1_best750/value_evaluation.json
```

## Environment

The code currently uses the existing environment only as a dependency runtime.
Compatibility shims live inside this project and do not modify the shared
environment or the RISE checkout. A dedicated environment can be created later
without changing the data, checkpoints, or commands apart from the Python path.

## Limitation

`three_object_passed_final` contains successful episodes. Negative annotated
behavior supplies local regressions, but calibrated failed terminal values need
explicit failed rollout episodes in a later data version.
