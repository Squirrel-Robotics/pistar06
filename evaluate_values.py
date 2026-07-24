#!/usr/bin/env python3
"""Summarize calibration and temporal ordering of generated frame values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def safe_mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    labels = np.load(args.labels, mmap_mode="r")
    predictions = np.load(args.predictions, mmap_mode="r")
    values = predictions["frame_value"]
    advantage = predictions["action_advantage"]
    progress_key = "progress_target" if "progress_target" in labels.files else "progress"
    progress = labels[progress_key]
    reward = labels["reward"]
    offsets = labels["episode_offsets"]
    finite = np.isfinite(values)

    correlations = None
    if finite.sum() > 1:
        correlations = float(np.corrcoef(values[finite], progress[finite])[0, 1])

    start_values = []
    end_values = []
    increasing_steps = 0
    comparable_steps = 0
    for episode in range(len(offsets) - 1):
        start, end = int(offsets[episode]), int(offsets[episode + 1])
        episode_values = values[start:end]
        valid = np.isfinite(episode_values)
        if not valid.any():
            continue
        valid_values = episode_values[valid]
        start_values.append(float(valid_values[0]))
        end_values.append(float(valid_values[-1]))
        pair_valid = valid[:-1] & valid[1:]
        comparable_steps += int(pair_valid.sum())
        increasing_steps += int((np.diff(episode_values)[pair_valid] > 0).sum())

    progress_bins = {}
    for low in np.arange(0.0, 1.0, 0.2):
        high = low + 0.2
        mask = finite & (progress >= low) & (progress < high if high < 1.0 else progress <= high)
        progress_bins[f"{low:.1f}-{high:.1f}"] = {
            "count": int(mask.sum()),
            "mean_value": safe_mean(values[mask]),
        }

    report = {
        "predictions": args.predictions,
        "labeled_frames": int(finite.sum()),
        "total_frames": int(len(values)),
        "value_progress_correlation": correlations,
        "value_mae_to_progress_target": safe_mean(np.abs(values[finite] - progress[finite])),
        "mean_episode_start_value": safe_mean(np.asarray(start_values)),
        "mean_episode_end_value": safe_mean(np.asarray(end_values)),
        "mean_episode_end_minus_start": (
            float(np.mean(np.asarray(end_values) - np.asarray(start_values))) if start_values else None
        ),
        "fraction_positive_one_step_delta": (
            float(increasing_steps / comparable_steps) if comparable_steps else None
        ),
        "mean_value_on_positive_reward_frames": safe_mean(values[finite & (reward > 0)]),
        "mean_value_on_negative_reward_frames": safe_mean(values[finite & (reward < 0)]),
        "mean_advantage_on_positive_reward_frames": safe_mean(advantage[finite & (reward > 0)]),
        "mean_advantage_on_negative_reward_frames": safe_mean(advantage[finite & (reward < 0)]),
        "progress_bins": progress_bins,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
