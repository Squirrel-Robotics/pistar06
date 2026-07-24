#!/usr/bin/env python3
"""Align reviewed reward annotations to a LeRobot v2 dataset.

The output is a compact, immutable NPZ sidecar. It does not rewrite parquet or
video files. This v0 labeler treats positive reviewed events as progress
milestones for a continuous multi-object task, while negative annotations with a
reviewed behavior start distribute their event reward across the behavior
interval.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc


def scalar_int_array(column) -> np.ndarray:
    values = column.combine_chunks().to_numpy(zero_copy_only=False)
    if values.dtype == object:
        values = np.asarray([int(np.asarray(value).reshape(-1)[0]) for value in values])
    return values.astype(np.int64, copy=False).reshape(-1)


def relative_bag_key(path: str) -> str:
    normalized = path.replace("\\", "/")
    marker = "/three_object_passed_final/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    return normalized.lstrip("/")


def nearest_index(timestamps: np.ndarray, stamp_ns: int) -> tuple[int, int]:
    pos = int(np.searchsorted(timestamps, stamp_ns))
    candidates = [index for index in (pos - 1, pos) if 0 <= index < len(timestamps)]
    if not candidates:
        raise ValueError("cannot align against an empty timestamp array")
    index = min(candidates, key=lambda candidate: abs(int(timestamps[candidate]) - stamp_ns))
    return index, abs(int(timestamps[index]) - stamp_ns)


def parquet_path(dataset_root: Path, episode_index: int, info: dict[str, Any]) -> Path:
    template = info["data_path"]
    return dataset_root / template.format(
        episode_index=episode_index,
        episode_chunk=episode_index // int(info.get("chunks_size", 1000)),
    )


def int_key_map(values: dict[str, Any] | None, default: dict[int, float]) -> dict[int, float]:
    if values is None:
        return default
    return {int(key): float(value) for key, value in values.items()}


def mark_window(target: np.ndarray, start: int, end: int, center: int, radius: int, value: float) -> None:
    left = max(start, center - radius)
    right = min(end, center + radius + 1)
    target[left:right] = np.maximum(target[left:right], value)


def assign_event_progress(
    progress: np.ndarray,
    unit_index: np.ndarray,
    start: int,
    end: int,
    positive_events: list[tuple[int, float]],
    *,
    fallback: str,
) -> int:
    length = end - start
    if length <= 0:
        return 0
    if not positive_events:
        if fallback == "time":
            progress[start:end] = np.arange(length, dtype=np.float32) / max(length - 1, 1)
        else:
            progress[start:end] = 0.0
        unit_index[start:end] = 0
        return 0

    by_frame: dict[int, float] = defaultdict(float)
    expanded_points = []
    for frame, weight in positive_events:
        if 0 <= frame < length and weight > 0:
            by_frame[int(frame)] += float(weight)
            expanded_points.append(int(frame))
    if not by_frame:
        progress[start:end] = 0.0
        unit_index[start:end] = 0
        return 0

    total = sum(by_frame.values())
    previous_frame = 0
    previous_value = 0.0
    cumulative = 0.0
    for frame, weight in sorted(by_frame.items()):
        cumulative += weight
        value = min(cumulative / total, 1.0)
        if frame >= previous_frame:
            progress[start + previous_frame : start + frame + 1] = np.linspace(
                previous_value,
                value,
                frame - previous_frame + 1,
                dtype=np.float32,
            )
        previous_frame = frame
        previous_value = value
    if previous_frame + 1 < length:
        progress[start + previous_frame + 1 : end] = previous_value

    points = np.asarray(sorted(expanded_points), dtype=np.int64)
    unit_index[start:end] = np.searchsorted(points, np.arange(length), side="right")
    return len(expanded_points)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    args = parser.parse_args()

    config = load_json(Path(args.config))
    dataset_root = Path(config["dataset_root"])
    info = load_json(dataset_root / "meta" / "info.json")
    episodes = list(iter_jsonl(dataset_root / "meta" / "episodes.jsonl"))
    episodes.sort(key=lambda row: int(row["episode_index"]))

    assignment_rows = list(iter_jsonl(Path(config["assignment_jsonl"])))
    negative_rows = list(iter_jsonl(Path(config["negative_span_jsonl"])))
    score_map = {int(key): float(value) for key, value in config["score_map"].items()}
    event_reward_map = int_key_map(config.get("event_reward_map"), score_map)
    progress_score_map = int_key_map(
        config.get("progress_score_map"),
        {score: max(float(score), 0.0) for score in score_map},
    )
    tolerance_ns = round(float(config["max_alignment_error_ms"]) * 1_000_000)
    positive_window_frames = int(config.get("positive_event_window_frames", 30))
    negative_window_frames = int(config.get("negative_event_window_frames", 30))
    positive_window_weight = float(config.get("positive_event_window_weight", 3.0))
    negative_window_weight = float(config.get("negative_event_window_weight", 5.0))
    negative_span_weight = float(config.get("negative_span_weight", 4.0))
    milestone_weight = float(config.get("milestone_weight", 5.0))
    progress_fallback = str(config.get("event_progress_fallback", "zero"))

    by_relpath: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_basename: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in assignment_rows:
        by_relpath[str(row["bag_relpath"]).replace("\\", "/")].append(row)
        by_basename[str(row["bag_basename"])].append(row)

    negative_by_event = {
        str(row["event_id"]): row
        for row in negative_rows
        if row.get("complete") and row.get("status") == "set"
    }

    lengths = np.asarray([int(row["length"]) for row in episodes], dtype=np.int64)
    if not np.array_equal(
        np.asarray([int(row["episode_index"]) for row in episodes]),
        np.arange(len(episodes), dtype=np.int64),
    ):
        raise ValueError("episode indices must be contiguous and start at zero")
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_frames = int(offsets[-1])

    reward = np.zeros(total_frames, dtype=np.float32)
    done = np.zeros(total_frames, dtype=np.bool_)
    progress = np.zeros(total_frames, dtype=np.float32)
    event_mask = np.zeros(total_frames, dtype=np.bool_)
    positive_event_mask = np.zeros(total_frames, dtype=np.bool_)
    negative_event_mask = np.zeros(total_frames, dtype=np.bool_)
    negative_span_mask = np.zeros(total_frames, dtype=np.bool_)
    milestone_mask = np.zeros(total_frames, dtype=np.bool_)
    sample_weight = np.ones(total_frames, dtype=np.float32)
    unit_index = np.zeros(total_frames, dtype=np.int64)
    episode_success = np.ones(len(episodes), dtype=np.bool_)

    report: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "episode_count": len(episodes),
        "frame_count": total_frames,
        "annotation_count": len(assignment_rows),
        "complete_negative_span_count": len(negative_by_event),
        "matched_annotations": 0,
        "unmatched_annotations": [],
        "alignment_error_ns": [],
        "score_counts": Counter(),
        "matched_by": Counter(),
    }

    for episode in episodes:
        ep = int(episode["episode_index"])
        length = int(episode["length"])
        start, end = int(offsets[ep]), int(offsets[ep + 1])
        if config.get("done_at_episode_end", True) and end > start:
            done[end - 1] = True

        source_bag = str(episode.get("source_bag", ""))
        relpath = relative_bag_key(source_bag)
        basename = Path(source_bag).name
        rows = by_relpath.get(relpath)
        matched_by = "relative_path"
        if rows is None:
            candidates = by_basename.get(basename, [])
            rows = candidates if len(candidates) == 1 or candidates else []
            matched_by = "basename"
        if not rows:
            milestone_count = assign_event_progress(
                progress,
                unit_index,
                start,
                end,
                [],
                fallback=progress_fallback,
            )
            report.setdefault("positive_milestones_per_episode", []).append(milestone_count)
            continue

        table = pq.read_table(
            parquet_path(dataset_root, ep, info),
            columns=["timestamp_ns", "frame_index"],
        )
        timestamps = scalar_int_array(table["timestamp_ns"])
        frame_indices = scalar_int_array(table["frame_index"])
        if len(timestamps) != length or not np.array_equal(frame_indices, np.arange(length)):
            raise ValueError(f"episode {ep} parquet frame structure does not match metadata")

        positive_events: list[tuple[int, float]] = []
        for row in rows:
            score = int(row["human_score"])
            if score not in event_reward_map:
                report["unmatched_annotations"].append(
                    {"event_id": row.get("event_id"), "reason": f"unknown score {score}"}
                )
                continue
            event_stamp = int(row["head_camera_header_stamp_ns"])
            point_index, point_error = nearest_index(timestamps, event_stamp)
            if point_error > tolerance_ns:
                report["unmatched_annotations"].append(
                    {
                        "event_id": row.get("event_id"),
                        "bag": relpath,
                        "reason": "alignment tolerance exceeded",
                        "error_ns": point_error,
                    }
                )
                continue

            mapped_score = event_reward_map[score]
            span = negative_by_event.get(str(row["event_id"])) if score < 0 else None
            if score < 0:
                event_mask[start + point_index] = True
                negative_event_mask[start + point_index] = True
            if span is not None:
                span_start, start_error = nearest_index(
                    timestamps, int(span["start_head_camera_header_stamp_ns"])
                )
                if start_error <= tolerance_ns and span_start <= point_index:
                    count = point_index - span_start + 1
                    reward[start + span_start : start + point_index + 1] += mapped_score / count
                    negative_span_mask[start + span_start : start + point_index + 1] = True
                    sample_weight[start + span_start : start + point_index + 1] = np.maximum(
                        sample_weight[start + span_start : start + point_index + 1],
                        negative_span_weight,
                    )
                    report["alignment_error_ns"].append(start_error)
                else:
                    reward[start + point_index] += mapped_score
            else:
                reward[start + point_index] += mapped_score
                event_mask[start + point_index] = True
                if score > 0:
                    positive_event_mask[start + point_index] = True
                    milestone_mask[start + point_index] = True
                    positive_events.append(
                        (point_index, progress_score_map.get(score, float(score)))
                    )
                else:
                    negative_event_mask[start + point_index] = True

            if score > 0:
                mark_window(
                    sample_weight,
                    start,
                    end,
                    start + point_index,
                    positive_window_frames,
                    positive_window_weight,
                )
                sample_weight[start + point_index] = max(sample_weight[start + point_index], milestone_weight)
            elif score < 0:
                mark_window(
                    sample_weight,
                    start,
                    end,
                    start + point_index,
                    negative_window_frames,
                    negative_window_weight,
                )

            report["matched_annotations"] += 1
            report["alignment_error_ns"].append(point_error)
            report["score_counts"][str(score)] += 1
            report["matched_by"][matched_by] += 1

        milestone_count = assign_event_progress(
            progress,
            unit_index,
            start,
            end,
            positive_events,
            fallback=progress_fallback,
        )
        report.setdefault("positive_milestones_per_episode", []).append(milestone_count)

    report["unmatched_annotation_count"] = len(report["unmatched_annotations"])
    errors = np.asarray(report.pop("alignment_error_ns"), dtype=np.int64)
    report["alignment_error_ms"] = {
        "max": float(errors.max() / 1e6) if len(errors) else None,
        "median": float(np.median(errors) / 1e6) if len(errors) else None,
        "p95": float(np.percentile(errors, 95) / 1e6) if len(errors) else None,
    }
    report["score_counts"] = dict(report["score_counts"])
    report["matched_by"] = dict(report["matched_by"])
    report["nonzero_reward_frames"] = int(np.count_nonzero(reward))
    report["positive_event_frames"] = int(np.count_nonzero(positive_event_mask))
    report["negative_event_frames"] = int(np.count_nonzero(negative_event_mask))
    report["milestone_frames"] = int(np.count_nonzero(milestone_mask))
    report["negative_span_frames"] = int(np.count_nonzero(negative_span_mask))
    report["reward_sum"] = float(reward.sum())
    report["sample_weight"] = {
        "mean": float(sample_weight.mean()),
        "max": float(sample_weight.max()),
        "weighted_frames": int(np.count_nonzero(sample_weight > 1.0)),
    }
    milestones = np.asarray(report.pop("positive_milestones_per_episode", []), dtype=np.int64)
    report["positive_milestones_per_episode"] = {
        "min": int(milestones.min()) if len(milestones) else None,
        "max": int(milestones.max()) if len(milestones) else None,
        "mean": float(milestones.mean()) if len(milestones) else None,
    }

    labels_path = Path(config["labels_path"])
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        labels_path,
        reward=reward,
        done=done,
        progress=progress,
        event_mask=event_mask,
        positive_event_mask=positive_event_mask,
        negative_event_mask=negative_event_mask,
        negative_span_mask=negative_span_mask,
        milestone_mask=milestone_mask,
        sample_weight=sample_weight,
        unit_index=unit_index,
        episode_success=episode_success,
        episode_offsets=offsets,
        episode_lengths=lengths,
    )
    report_path = Path(config["alignment_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
